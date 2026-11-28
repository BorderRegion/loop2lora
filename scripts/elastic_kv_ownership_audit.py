"""Independently infer frontier ownership and past SLO misses from recorded client clocks."""
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from elastic_kv_ownership import OPEN, ROOT, records, save


def missed(client, time):
    arrivals = client["deliveries_ns"]
    paid = bisect_right(arrivals,time)
    if not paid:
        return time>client["ttft_due_ns"]
    if arrivals[0]>client["ttft_due_ns"]:
        return True
    gap = client["itl_limit_ns"]
    if any(b-a>gap for a,b in zip(arrivals[:paid],arrivals[1:paid])):
        return True
    return paid<len(arrivals) and time-arrivals[paid-1]>gap


def main(folder, output):
    fixed = json.loads((folder/"fixed.json").read_bytes())["panels"]
    paired = json.loads((folder/"paired.json").read_bytes())
    manifest = json.loads((ROOT/"trace-prompts.json").read_bytes())
    prompts = {r["row"]:r["models"]["ouro"]["tokens"] for r in manifest["requests"]}
    panels = {}
    clocks = {}
    for name in OPEN:
        events = records(ROOT/(name+".jsonl"))
        clients = {r["row"]:r for r in events if r["kind"]=="served"}
        slots = {r["slot"]:r["row"] for r in events if r["kind"]=="admitted"}
        classified = Counter()
        past = 0
        earliest_starts = []
        for e in (r for r in events if r["kind"]=="tick"):
            # Every listed owner has already received its first token; all prior dispatches have returned.
            earliest_starts.append(max(past,*(clients[slots[s]]["deliveries_ns"][0] for s,_,_ in e["work"])))
            for s,_,pos in e["work"]:
                r = slots[s]
                j = pos-prompts[r]
                frontier = bisect_right(clients[r]["deliveries_ns"][1:],past)
                classified["historical" if j<frontier else "frontier" if j==frontier else "tentative"] += 1
            past = e["host_return_ns"]
        counts = fixed[name]["counts"]
        assert all(classified[k]==counts[k+"_rows"] for k in ("historical","frontier","tentative"))
        paid = sum(c["depth"]*(len(c["words"])-1) for c in clients.values())
        assert paid-classified["frontier"]==counts["inherited_visits"]
        assert counts["discarded_rows"]==sum(classified.values())-paid
        panels[name] = dict(mandatory_target_rows=paid,dispatch_rows=sum(classified.values()),
                            archived_slo_pass=sum(c["slo_pass"] for c in clients.values()),rows=sorted(clients))
        arm=name.split("-")[1]
        if arm not in paired["retained"]:
            continue
        info={}
        for r,i,v,tick,_,_ in paired["retained"][arm]:
            at=earliest_starts[tick]
            info[r,i,v]=dict(row=r,start_lower_ns=at,already_missed=missed(clients[r],at))
        clocks[arm]=info
    comparison={}
    for arm,info in clocks.items():
        other=clocks["margin" if arm=="uniform" else "uniform"]
        by={}
        for r in sorted({k[0] for k in info}):
            items=[v for k,v in info.items() if k[0]==r]
            unique=[v for k,v in info.items() if k[0]==r and k not in other]
            by[r]=dict(retained=len(items),already_missed=sum(v["already_missed"] for v in items),
                       unique=len(unique),unique_already_missed=sum(v["already_missed"] for v in unique),
                       earliest_retained_dispatch_lower_ns=min(v["start_lower_ns"] for v in items))
        comparison[arm]=by
    save(output,dict(fixed_sha256=sha256((folder/"fixed.json").read_bytes()).hexdigest(),
                     paired_sha256=sha256((folder/"paired.json").read_bytes()).hexdigest(),
                     open_device_runs=panels,retained_work_at_issue=comparison,
                     scope="Actual publication history is immutable up to each issue. Start times are "
                     "conservative lower bounds; an already missed contract cannot recover later."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.directory,args.output)
