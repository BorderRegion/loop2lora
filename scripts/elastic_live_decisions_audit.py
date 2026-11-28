"""Check the retained-work and deadline counts from last physical writes and client receipt clocks."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path


def audit(directory):
    raw = [json.loads(line) for line in Path("evidence/207/ouro4-three-slot-competition.jsonl").read_bytes().splitlines()]
    reference = {r["row"]: r for r in raw if r["kind"] == "reference"}
    bills = {(r["block"], r["policy"]): r for r in json.loads((directory/"panels.json").read_bytes())["panels"]}
    divergences = json.loads((directory/"first-divergence.json").read_bytes())["blocks"]
    audited = []
    originals = {}
    for run in (r for r in raw if r["kind"] == "service"):
        block, policy = run["block"], run["policy"]
        bill = bills[block, policy]
        events = run["ticks"]
        originals[block, policy] = events
        depth = raw[0]["depth"]
        receipts = sorted((j, run["clients"][s]["deliveries_ns"][i])
                          for j, t in enumerate(events) for s, v, i, _, _ in t["readouts"] if v+1 == depth)
        assert [stamp for _, stamp in receipts] == sorted(stamp for _, stamp in receipts)
        assert len(receipts) == sum(len(c["words"])-1 for c in run["clients"])
        # A paid write serving a real output survives exactly when it is the last
        # physical write of that (request, visit, input) before its final commit.
        last = {tuple(row): j for j, t in enumerate(events) for row in t["rows"]}
        kept = set()
        for slot, c in enumerate(run["clients"]):
            stamps = [0, *c["deliveries_ns"]]
            limit = reference[c["row"]]["itl_ns"]
            publication = [j for j, t in enumerate(events) for s, v, _, _, _ in t["readouts"] if s == slot and v+1 == depth]
            tally = Counter()
            for i in range(len(publication)):
                for visit in range(depth):
                    tick = last[slot, visit, i]
                    assert tick <= publication[i]
                    if i == bisect_left(publication, tick):
                        continue
                    kept.add((slot, visit, i, tick))
                    lo = max((ts for j, ts in receipts if j < tick), default=0)
                    hi = min((ts for j, ts in receipts if j >= tick), default=run["elapsed_ns"])
                    # Only client gaps that have passed their own deadline at
                    # this possible decision time can already have failed.
                    def lost(t):
                        return any(b-a > limit and t > a+limit for a, b in zip(stamps, stamps[1:]))
                    state = "already_missed" if lost(lo) else "unresolved" if lost(hi) else "still_live"
                    tally[state] += 1
            assert dict(tally) == bill["clients"][str(slot)]["retained_by_owner_status_at_issue"]
        all_rows = sum(len(t["rows"]) for t in events)
        required = depth * len(receipts)
        assert len(kept) == bill["counts"]["inherited_visits"]
        assert all_rows-required == bill["counts"]["discarded_rows"]
        result = dict(block=block, policy=policy, mandatory_rows=required, retained=len(kept), discarded=all_rows-required)
        if policy in ("generic", "margin"):
            idx = divergences[block]["common_dispatches"]
            first = divergences[block]["first_different_actions"][policy]
            by_clock = [max(ts for j, ts in receipts if j < idx), min(ts for j, ts in receipts if j >= idx)]
            assert by_clock == first["issue_bounds_ns"]
            retained_optional = [r for r in events[idx]["allocation"]["optional"] if (*r, idx) in kept]
            assert retained_optional == first["surviving_optional"]
            over = [c["deliveries_ns"][0]-reference[c["row"]]["itl_ns"] for c in run["clients"]]
            assert all(x > 0 for x in over)
            # Give back the entire run's measured capture charge before the
            # first client receipt. This is an accounting sensitivity only.
            result.update(first_change_tick=idx, observed_first_gap_excess_ns=over,
                          min_excess_after_freeing_all_capture_ns=min(over)-round(run["capture_ms"]*1e6))
        audited.append(result)
    for block, diff in enumerate(divergences):
        g, m = originals[block, "generic"], originals[block, "margin"]
        assert all(g[j] == m[j] for j in range(diff["common_dispatches"]))
        idx = diff["common_dispatches"]
        assert g[idx]["rows"] != m[idx]["rows"]
    with (directory/"audit.json").open("x") as stream:
        json.dump(dict(panels=audited, method="last physical write per native input and independent client receipt times"),
                  stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
