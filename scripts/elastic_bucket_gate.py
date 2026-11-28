"""Reprice the twelve-arrival Gate 0 window under a fixed menu of Core graph widths."""

import argparse
import json
from pathlib import Path

from elastic_arrival_dual import check, epochs, separator
from elastic_arrival_envelope import CLOCK, CORE, HEAD, INCUMBENT, MANIFEST, digest, price_table
from elastic_arrival_schedule import PAID, PREFILL, RULE, costs, load_refs, prefill_prices
from elastic_entry_intervals import certificate_check, problem, solve
from elastic_entry_sources import LOGS, PARENT
from elastic_entry_wave import buffered_delivery, replay
from elastic_entry_witness import lane


BOUNDS = Path("evidence/218/source-bounds.json")
WITNESSES = Path("evidence/218/buffered-witnesses.jsonl")


def four_request_bound(group, end, events, prefill, core, head):
    # Give every successor input at the first possible instant and allow arbitrary pairing.
    obligations = []
    for offer in group:
        visits = len(events[offer.row])
        obligations.append(dict(row=offer.row, release=offer.release, first=offer.first_due,
                                due=min(end, offer.first_due + visits * offer.gap),
                                work=visits * offer.depth, span=((visits + 1) // 2) * offer.depth,
                                prefill=prefill[offer.row]))
    proof = separator(obligations, 2, core)
    if proof:
        demand, supply = check(obligations, epochs(obligations), 2, core, proof["weights"])
        assert demand > supply
        return dict(rows=proof["rows"], kind="whole_requests", proof=proof)
    # Also price prefill precedence, token-range deadlines and mandatory final readouts.
    subproblem = problem(group, end, events, "given", prefill, core, head, stride=24)
    proof = solve(subproblem, core)
    if proof:
        demand, supply = certificate_check(subproblem, core, proof["weights"])
        assert demand > supply
    return dict(rows=[o.row for o in group], kind="token_ranges", stride=24, proof=proof)


def price_witness(record, offers, end, events, prefill, core, head):
    group = [o for o in offers if o.row in record["group"]]
    lanes = [lane(o, end, events[o.row], "recent", prefill[o.row], core, head) for o in group]
    now = group[0].release
    ready = [[] for _ in lanes]
    progress = [0] * len(lanes)
    widths = {}
    for active, _ in record["witness"]["actions"]:
        if any(progress[i] == 0 for i in active):
            i, = active
            now = max(now, group[i].release) + prefill[group[i].row]
        else:
            width = sum(lanes[i].cells[progress[i]] for i in active)
            reads = sum(lanes[i].reads[progress[i]] for i in active)
            now += core[width] + head[reads]
            widths[width] = widths.get(width, 0) + 1
        for i in active:
            for position in lanes[i].outputs[progress[i]]:
                assert position == len(ready[i])
                ready[i].append(now)
            progress[i] += 1
    clients = []
    for offer, local, pos, clocks in zip(group, lanes, progress, ready, strict=True):
        assert pos == len(local.cells)
        delivery, peak = buffered_delivery(clocks, offer)
        gap = max(b - a for a, b in zip(delivery, delivery[1:]))
        passed = delivery[0] <= offer.first_due and gap <= offer.gap and delivery[-1] <= end
        clients.append(dict(row=offer.row, first_ns=delivery[0], max_gap_ns=gap,
                            final_ns=delivery[-1], peak_buffer=peak, passed=passed))
    return dict(finish_ns=now, widths=widths, clients=clients)


def build():
    offers, end, estimates, full_core, head = costs()
    prefill = prefill_prices("paid_guest", estimates)
    menu = {int(w): t for w, t in json.loads(CORE.read_bytes())["price_menus_ns"]["bare_core"].items()}
    events = {int(row): ev for row, ev in json.loads(BOUNDS.read_bytes())["events"].items()}
    parent = json.loads(PARENT.read_bytes())["panels"]["paid_guest"]["live_given_2"]
    assert parent["max_requests"] == 4
    record, = (w for w in map(json.loads, WITNESSES.read_bytes().splitlines()) if w["source"] == "copy_correct")
    refs = load_refs(LOGS)
    for group in parent["maximum_candidate_sets"]:
        for row in group:
            assert refs[row]["complete"] and len(events[row]) + 1 == len(refs[row]["words"])
    cutoff = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    window_rows = {o.row for o in offers}
    length_bin = {r["row"]: next(b for b in (512, 1024, 2048, 4096) if r["models"]["ouro"]["tokens"] <= b)
                  for r in json.loads(MANIFEST.read_bytes())["requests"] if r["row"] in window_rows}

    def admit(offer, active, now):
        return (len(active) < 3 and estimates[offer.row][1] <= cutoff
                and now + prefill[offer.row] <= offer.first_due)

    def admit_same_bin(offer, active, now):
        return (admit(offer, active, now) and len(active) < 2 and
                all(s.o.depth == offer.depth and length_bin[s.o.row] == length_bin[offer.row] for s in active))

    reports = {}
    for label, widths in (("all", sorted(menu)), ("fixed", [1, 4, 8, 16, 32]),
                          ("fixed_plus_two", [1, 2, 4, 8, 16, 32])):
        core = price_table({w: menu[w] for w in widths})
        assert all(a >= b for a, b in zip(core, full_core, strict=True))
        groups = [four_request_bound([o for o in offers if o.row in ids], end, events, prefill, core, head)
                  for ids in parent["maximum_candidate_sets"]]
        upper = 3 if all(g["proof"] for g in groups) else 4
        controls = {}
        for name, arm, admission in (("deadline_three", "deadline", admit),
                                     ("cdb_same_bin_two", "native", admit_same_bin)):
            ordinary = replay(offers, end, refs, events, prefill, core, head, "none", arm,
                              "all", 2, "wait", admission=admission, log=True)
            passed = [c["row"] for c in ordinary["clients"] if c["passed"]]
            within_window = offers[0].row in passed and ordinary["end_ns"] <= end
            controls[name] = dict(lower=len(passed) if within_window else 0, finish_ns=ordinary["end_ns"],
                                  passed=passed, declined=ordinary["declined"], clients=ordinary["clients"])
        ordinary_lower = max(c["lower"] for c in controls.values())
        witness = price_witness(record, offers, end, events, prefill, core, head)
        survives = all(c["passed"] for c in witness["clients"])
        if label == "all":
            assert survives and witness["finish_ns"] == record["witness"]["end_ns"] and ordinary_lower == 3
            for c, stored in zip(witness["clients"], record["witness"]["clients"], strict=True):
                assert c["final_ns"] == stored["delivery"][-1] and c["peak_buffer"] == stored["peak_buffer"]
        if survives:
            assert not next(g for g in groups if g["rows"] == record["group"])["proof"]
        assert ordinary_lower <= upper
        reports[label] = dict(widths=widths, core_price_ns_through_eight=core[1:9],
                              ordinary_lower=ordinary_lower, ordinary_controls=controls, handback_ns=end,
                              perfect_input_upper=upper, four_request_exclusions=groups,
                              repriced_copy_witness=witness)
    sources = [CORE, HEAD, BOUNDS, PARENT, WITNESSES, PREFILL, PAID, RULE, CLOCK, INCUMBENT, MANIFEST, *LOGS]
    return dict(sources={str(s): digest(s) for s in sources}, panels=reports,
                scope="Two live native positions per request, incumbent retained, fixed paid-guest window. "
                      "Restricted calibrated Core tariffs with free padding or partitioning, unchanged "
                      "head and prefill tariffs. This is a price-model check, not a timed service trial.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build()
    with args.output.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"))
        stream.write("\n")
