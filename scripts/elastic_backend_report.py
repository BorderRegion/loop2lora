"""Audit the native serving clocks and price reuse of request-length-specific graphs."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from math import ceil
from pathlib import Path

from elastic_block_report import audit_run, percentile_ns, read_log, sha


def repetitions(base, candidate, target):
    """Minimum panel executions including its first capture, at observed cold/hot prices."""
    cold_credit, repeat_credit = (base[i] - target*candidate[i] for i in (0, 1))
    if cold_credit >= 0:
        return 1
    if repeat_credit <= 0:
        return None
    return 1 + ceil(-cold_credit/repeat_credit)


def runs(files, manifest, deadlines, earlier):
    requests = {r["row"]: r for r in json.loads(manifest.read_bytes())["requests"]}
    doc = json.loads(deadlines.read_bytes())
    table = next(c["deadline_table"] for c in doc["panels"] if c["model"] == "ouro")
    previous = {r["row"]: r for r in read_log(earlier) if r["kind"] == "reference"}
    audits = []
    for path in files:
        report = audit_run(path, requests, table, sha(manifest), baseline="current")
        raw = read_log(path)
        refs = [r for r in raw if r["kind"] == "reference"]
        timings = {(r["arm"], r["order"]): r for r in raw if r["kind"] == "arm"}
        if len({r["panel"] for r in refs}) != 1 or len(refs) != 2:
            raise ValueError("expected one two-client panel per process")
        report["references"] = [{k: r[k] for k in ("row", "length", "mode", "seed", "bank_install_ns")}
                                for r in refs]
        report["outputs_checked_per_client"] = [len(r["words"])-1 for r in refs]
        report["independent_prefill_comparison"] = []
        for ref in refs:
            if ref["row"] in previous:
                other = previous[ref["row"]]
                if (other["length"], other["mode"], other["seed"]) != (ref["length"], ref["mode"], ref["seed"]):
                    raise ValueError("different native request")
                mismatch = {k: [i for i, (x, y) in enumerate(zip(ref[k], other[k], strict=True)) if x != y]
                            for k in ("words", "logits", "kv")}
                report["independent_prefill_comparison"].append(dict(row=ref["row"], changed_indices=mismatch))
        costs = defaultdict(dict)
        for row in report["rows"]:
            name, order = row["arm"], row["order"]
            trial = timings[name, order]
            row["graph_counters"] = trial["counters"]
            row["observed_widths"] = sorted({b["positions"] for b in trial["blocks"]})
            costs[name][order] = row["elapsed_ns"]
            for client, lane in zip(row["clients"], trial["lanes"], strict=True):
                if client["row"] != lane["row"]:
                    raise ValueError("client ordering changed")
                clock = lane["delivery_ns"]
                client["p50_gap_ns"] = percentile_ns([b-a for a, b in zip(clock, clock[1:])], .5)
        report["repetitions_including_first_capture"] = {}
        if "owned" in costs:
            report["equal_cost_hit_fraction_vs_bulk"] = {}
            for name in ("current", "bulk"):
                report["repetitions_including_first_capture"][name] = {
                    str(q): repetitions(costs[name], costs["owned"], Fraction(q)) for q in ("1.00", "1.15")}
            cold, hot = (costs["owned"][i] for i in (0, 1))
            if cold > hot:
                for order, phase in ((0, "cold"), (1, "hot")):
                    report["equal_cost_hit_fraction_vs_bulk"][phase] = (cold-costs["bulk"][order])/(cold-hot)
        audits.append(report)
    return dict(manifest_sha256=sha(manifest), deadlines_sha256=sha(deadlines),
                earlier_reference_sha256=sha(earlier), runs=audits)


def span(a, b):
    """Absolute lower token position and half-open range of lockstep visits, in either slot order."""
    x, y = sorted((a["models"]["ouro"]["tokens"], b["models"]["ouro"]["tokens"]))
    return y - x, x, x + min(a["output_budget"], b["output_budget"]) - 1


def count_intersection(lo, hi, intervals):
    cursor, total = lo, 0
    for a, b in sorted(intervals):
        left, right = max(cursor, a), min(hi, b)
        if right > left:
            total += right-left
            cursor = right
    return total


def shape_report(manifest, reports):
    requests = json.loads(manifest.read_bytes())["requests"]
    measured = []
    for report in reports:
        if not any(r["arm"] == "owned" for r in report["rows"]):
            continue
        (a, b) = report["references"]
        x, y = sorted((a["length"], b["length"]))
        measured.append(dict(panel=report["rows"][0]["panel"], rows=[a["row"], b["row"]], delta=y-x,
                             start=x, stop=x+min(report["outputs_checked_per_client"])))
    for i, case in enumerate(measured):
        prior = [(p["start"], p["stop"]) for p in measured[:i] if p["delta"] == case["delta"]]
        case["keys_seen_in_prior_measured_pairs"] = 4*count_intersection(case["start"], case["stop"], prior)

    # All previous requests get their full allowed history for free, even if they have not finished.
    paired, any_pairs, owners = defaultdict(list), defaultdict(list), defaultdict(set)
    past, cases, unpaired = [], [], []
    for quarter in sorted({r["quarter"] for r in requests}):
        batch = sorted((r for r in requests if r["quarter"] == quarter and r["ouro_depth"] == 4),
                       key=lambda r: (r["arrival_100ns"], r["row"]))
        for i in range(0, len(batch), 2):
            group = batch[i:i+2]
            if len(group) == 2:
                a, b = group
                delta, lo, stop = span(a, b)
                entry = dict(quarter=quarter, rows=[a["row"], b["row"]], delta=delta, start=lo)
                for label, end in (("first_23", min(stop, lo+23)), ("output_caps", stop)):
                    # Any two distinct past clients may be advanced to independent positions.
                    staggered = single_keys = 0
                    for x in range(lo, end):
                        left, right = owners.get(x), owners.get(x+delta)
                        single_keys += int(bool(left)) + int(bool(right))
                        if left and right and (len(left)>1 or len(right)>1 or left != right):
                            staggered += 1
                    adjacent = count_intersection(lo, end, paired[delta])
                    arbitrary = count_intersection(lo, end, any_pairs[delta])
                    if not 0 <= adjacent <= arbitrary <= staggered <= end-lo:
                        raise ValueError("shape reuse relaxations are not nested")
                    entry[label] = dict(positions=end-lo, earlier_adjacent=adjacent,
                                        any_earlier_synchronous_pair=arbitrary,
                                        arbitrary_earlier_staggered_pair=staggered,
                                        single_slot_positions_seen=single_keys)
                cases.append(entry)
                paired[delta].append((lo, stop))
            else:
                unpaired.append(group[0]["row"])
            for r in group:
                for prev in past:
                    d, start, end = span(prev, r)
                    any_pairs[d].append((start, end))
                start = r["models"]["ouro"]["tokens"]
                for p in range(start, start+r["output_budget"]-1):
                    owners[p].add(r["row"])
                past.append(r)
    totals = {}
    for name, subset in (("all", cases), ("heldout", [c for c in cases if c["quarter"] >= 2])):
        totals[name] = {}
        for label in ("first_23", "output_caps"):
            fields = cases[0][label]
            totals[name][label] = {k: sum(c[label][k] for c in subset) for k in fields}
            totals[name][label]["pairs"] = len(subset)
            totals[name][label]["pairs_with_adjacent_hit"] = sum(c[label]["earlier_adjacent"] > 0 for c in subset)
    return dict(manifest_sha256=sha(manifest), measured_pairs=measured, totals=totals, pairs=cases,
                unpaired=unpaired, model="Ouro-4", depth4_requests=len(past), manifest_requests=len(requests),
                assumptions="Consecutive depth-4 arrivals per quarter start together after their first outputs. "
                            "History persists across quarters. Prior work is free up to both output caps. "
                            "Infinite cache, either slot order, fixed equivalent backing addresses, no eviction or EOS. "
                            "Counts are joint positions; four graph keys per position. Single-slot counts use "
                            "twice as many positions. The third relaxation admits independent offsets for past clients.")


def main(args):
    src = Path("evidence/207")
    manifest = src/"trace-prompts.json"
    report = runs(args.runs, manifest, src/"ouro-prefill-deadline-bound.json",
                  Path("evidence/211/two-clients.jsonl"))
    for filename, result in (("serving-clocks.json", report),
                             ("shape-reuse.json", shape_report(manifest, report["runs"]))):
        (args.directory/filename).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    main(parser.parse_args())
