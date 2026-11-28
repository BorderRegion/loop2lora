"""Charge the same native work while changing prefill admission or the priority of a stream already late."""

import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest, records
from elastic_arrival_schedule import PREFILL, RULE
from elastic_stopping_cases import partition
from elastic_stopping_windows import read_native
from elastic_whole_inputs import CAPACITY, data, full_window, outcome, prices
from elastic_whole_reserve import run


def build_guard():
    panel = next(v for v in json.loads(PREFILL.read_bytes())["panels"] if v["model"] == "ouro")
    path = PREFILL.parent / panel["source"]
    assert digest(path) == panel["source_sha256"]
    measured = {r["row"]: r for r in records(path) if r["kind"] == "request"}
    by_cell = {}
    for entry in panel["deadline_table"]:
        if entry["slo"] != "relaxed":
            continue
        group = [measured[r] for r in entry["rows"]]
        assert len(group) == 3 and all(r["depth"] == entry["depth"] and r["upper"] == entry["upper"] for r in group)
        by_cell[entry["depth"], entry["upper"]] = [(r["row"], r["ttft_ns"]) for r in group]
    return by_cell, path


def describe(rec, offers, pref):
    by = {o.row: o for o in offers}
    admission = {}
    for row, release, begin, predicted, _ in rec["admission"]:
        o = by[row]
        admission[row] = dict(arrival=release, start=begin, predicted=predicted, actual=begin + pref[row],
                              first_due=o.first_due, predicted_slack=o.first_due - predicted)
    return dict(admission=admission, clients=rec["clients"], passed=rec["passed"], declined=rec["declined"],
                drain_ns=rec["drain_ns"], weight_and_reserved_kv_bytes=rec["max_weights_and_reserved_kv_bytes"])


def main(native, output):
    refs, _, core, head, _, observed, sources = data()
    fresh, new = read_native(native, refs, observed)
    capacity = json.loads(CAPACITY.read_bytes())
    cutoff = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    cells, calibration = build_guard()
    panels = {}
    for q in (2, 3):
        for scale in (1, 20):
            offers = full_window(q, scale)
            guard = {o.row: max(t for _, t in cells[o.depth, min(edge for d, edge in cells
                                                                  if d == o.depth and o.prompt <= edge)])
                     for o in offers}
            cap = {o.row: o.cap for o in offers}
            for tariff in ("dev", "paid", "fresh"):
                pref = prices(offers, fresh if tariff == "fresh" else observed, "dev" if tariff == "dev" else "paid")
                for policy in ("reserve", "reserve_dev"):
                    for control in ("original", "guard", "background"):
                        knobs = dict(prefill_guard=guard if control == "guard" else None,
                                     background_after_miss=control == "background")
                        rec = run(offers, cap, pref, core, head, policy, capacity, cutoff, **knobs)
                        result = {"announced": describe(rec, offers, pref)}
                        for world in ("earliest", "cap"):
                            lengths = {o.row: outcome(o, refs, world) for o in offers}
                            actual = run(offers, lengths, pref, core, head, policy, capacity, cutoff, **knobs)
                            result[world] = describe(actual, offers, pref)
                        if scale == 1 and control != "original":
                            result["partition"] = partition(offers, refs, pref, core, head, policy, capacity,
                                                            cutoff, False, **knobs)
                        panels[f"q{q}/x{scale}/{tariff}/{policy}/{control}"] = result
    offers = full_window(3, 1)
    base = prices(offers, observed, "paid")
    sizes = {o.row: outcome(o, refs, "cap") for o in offers}
    substitutions = {}
    for row in sorted(set(base) & set(new)):
        pref = base | {row: new[row][0][1]}
        cert = partition(offers, refs, pref, core, head, "reserve_dev", capacity, cutoff, False)
        rec = run(offers, sizes, pref, core, head, "reserve_dev", capacity, cutoff)
        substitutions[row] = dict(old_ns=base[row], new_ns=pref[row], partition=cert,
                                  service=describe(rec, offers, pref))
    sources[str(native)] = digest(native)
    sources[str(calibration)] = digest(calibration)
    with output.open("x") as f:
        json.dump(dict(sources=sources, development={f"{d}/{e}": v for (d, e), v in cells.items()},
                       panels=panels, substitutions=substitutions,
                       scope="All admissions use estimates frozen on development. The guard uses three "
                             "development first tokens per cell. Late streams retain KV and complete their "
                             "full native request at background priority. Padded reservations idle after EOS. "
                             "Each price substitution is a scenario, not a repeated device service run."),
                  f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.native, args.output)
