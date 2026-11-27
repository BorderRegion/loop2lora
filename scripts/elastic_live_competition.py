"""Find mixed-request service decisions and incumbent/prefill collisions on recorded clocks."""

import argparse
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from elastic_block_report import read_log, sha


def live_at(stream, time_ns):
    delivered = stream["deliveries_ns"]
    count = bisect_right(delivered, time_ns)
    if not count:
        return time_ns <= stream["ttft_due_ns"]
    limit = stream["itl_limit_ns"]
    return (delivered[0] <= stream["ttft_due_ns"]
            and time_ns-delivered[count-1] <= limit
            and all(b-a <= limit for a,b in zip(delivered[:count-1], delivered[1:count])))


def panel(path, manifest_sha, prices_sha, windows):
    records = read_log(path)
    setup = records[0]
    if (setup["manifest_sha256"] != manifest_sha or setup["bounds_sha256"] != prices_sha
            or setup["model"] != "ouro" or len(setup["quarters"]) != 1 or records[-1]["kind"] != "complete"):
        raise ValueError("run did not complete with the requested trace and prices")
    served = {r["row"]:r for r in records if r["kind"] == "served"}
    arrivals = {r["row"]:r for r in records if r["kind"] == "arrival"}
    rejected = {r["row"]:r for r in records if r["kind"] == "rejected"}
    quarter = setup["quarters"][0]
    scale = setup.get("scale", setup.get("time_scale"))
    window = next(w for w in windows if w["quarter"] == quarter and w["time_scale"] == scale)
    jobs = {j["row"]:j for j in window["jobs"]}
    if arrivals.keys() != jobs.keys() or set(served) & set(rejected) or set(served) | set(rejected) != set(jobs):
        raise ValueError("incomplete or overlapping request populations")
    for key, arrival in arrivals.items():
        if (arrival["external_ns"],arrival["ttft_due_ns"]) != (jobs[key]["ready_ns"],jobs[key]["ttft_due_ns"]):
            raise ValueError("prefill floor and measured arrival clocks disagree")

    counts, first, slots = Counter(), {}, {}
    last_return = 0
    for rec in records:
        if rec["kind"] == "admitted":
            slots[rec["slot"]] = rec["row"]
        elif rec["kind"] == "tick":
            roots = {}
            for slot,visit,position in rec["work"]:
                row = slots[slot]
                earliest = (position, visit)
                if row not in roots or earliest < roots[row]:
                    roots[row] = earliest
            # Previous host return and all first-token deliveries precede this dispatch.
            before = max([last_return] + [served[r]["deliveries_ns"][0] for r in roots])
            last_return = rec["host_return_ns"]
            if before > last_return:
                raise ValueError("impossible launch/receipt clock")
            if len(roots) < 2:
                continue
            live = sorted(row for row in roots if live_at(served[row], before))
            counts[len(live)] += 1
            if len(live) not in first:
                first[len(live)] = dict(earliest_possible_start_ns=before,root_position_visit=roots,live=live)
    if any(r["slo_pass"] != live_at(r, r["deliveries_ns"][-1]) for r in served.values()):
        raise ValueError("terminal SLO does not reproduce")

    overlaps = []
    for row, rejection in rejected.items():
        arrival = arrivals[row]
        for incumbent in served.values():
            first_word, last_word = incumbent["deliveries_ns"][0], incumbent["deliveries_ns"][-1]
            if (incumbent["slo_pass"] and first_word < arrival["external_ns"]
                    and arrival["ttft_due_ns"] < last_word):
                floor = Fraction(jobs[row]["min_work_ns"])
                overlaps.append(dict(incoming=row,depth=jobs[row]["depth"],length=jobs[row]["length"],
                                     rejection=rejection["reason"],arrival_ns=arrival["external_ns"],
                                     ttft_due_ns=arrival["ttft_due_ns"],input_core_floor_ns=str(floor),
                                     successful_resident=incumbent["row"],resident_itl_ns=incumbent["itl_limit_ns"],
                                     resident_first_ns=first_word,resident_last_ns=last_word,
                                     floor_exceeds_resident_itl=floor > incumbent["itl_limit_ns"]))
    return dict(source=str(path),sha256=sha(path),scale=scale,quarter=quarter,offered=len(arrivals),
                served=len(served),met=sum(r["slo_pass"] for r in served.values()),
                multi_request_ticks=sum(counts.values()),at_most_viable=dict(sorted(counts.items())),
                first=first,rejected_whole_ttft_inside_successful_delivery_span=overlaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    manifest_sha = sha(Path("evidence/207/trace-prompts.json"))
    prices = Path("evidence/207/ouro-prefill-deadline-bound.json")
    source = json.loads(prices.read_bytes())
    if source["manifest_sha256"] != manifest_sha:
        raise ValueError("different prefill relaxation")
    windows = next(x["windows"] for x in source["panels"] if x["model"] == "ouro")
    prices_sha = sha(prices)
    reports = [panel(path, manifest_sha, prices_sha, windows) for path in args.runs]
    args.output.write_text(json.dumps(dict(manifest_sha256=manifest_sha,floor_sha256=prices_sha,panels=reports),
                                      indent=2)+"\n")
