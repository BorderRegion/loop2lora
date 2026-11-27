"""Price contiguous and split ingress work on original incumbent token clocks."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from elastic_admission import cost


CAPACITY = 32


def pace(itl):
    return 7*itl//8


def available_ns(last_release, queued, spacing, now, resume):
    return last_release + (queued+1)*spacing - now - resume


def choose(offers, now, reserve):
    feasible = [o for o in offers if o["arrival"] <= now and now+o["prefill"] <= o["due"]
                and o["whole"] <= reserve]
    return min(feasible,key=lambda o:(o["due"],o["whole"],o["row"]),default=None)


def split_room(ready, j, due, limit):
    """Place each remaining native token computation just before its latest delivery."""
    start = ready[j]
    room = 0
    for i in range(j+1,len(ready)):
        free = limit - (ready[i]-ready[i-1])
        if free < 0:
            raise ValueError("a baseline incumbent is already late")
        room += max(0,min(due-start,free))
        start += limit
        if start >= due:
            return room
    return room + max(0,due-start)


def capacities(stream, offer, next_start):
    ready = stream["deliveries_ns"]
    limit = stream["itl_limit_ns"]
    drain = next_start - ready[-1] if next_start is not None else None
    caps = {}
    def record(name, room, j):
        if room >= 0 and (name not in caps or room>caps[name]["ns"]):
            caps[name] = dict(ns=room,at_word=j+1,boundary_ns=ready[j])
    for j, (when,nxt) in enumerate(zip(ready,ready[1:])):
        if not offer["arrival"] <= when <= offer["due"]:
            continue
        residual = offer["due"]-when
        immediate = limit-(nxt-when)
        buffered = min(ready[0]+i*limit-ready[i] for i in range(j+1,len(ready)))
        for name, room in (("uncut_immediate",immediate),("uncut_buffered",buffered)):
            record(name,min(residual,room),j)
            if drain is not None:
                record(name+"_drain",min(residual,room,drain),j)
            if offer["prefill"] <= residual:
                record(name+"_whole",room,j)
                if drain is not None:
                    record(name+"_whole_drain",min(room,drain),j)
        split = split_room(ready,j,offer["due"],limit)
        record("split",split,j)
        if drain is not None:
            record("split_drain",min(split,drain),j)
    return caps


def replay(stream, offers, resume):
    queued = 0
    ready = stream["deliveries_ns"]
    last = ready[0]
    spacing = pace(stream["itl_limit_ns"])
    for index,now in enumerate(ready[:-1]):
        if index:
            # Mature queued deliveries even when the producer was running a native token.
            count = min(queued,(now-last)//spacing)
            last += count*spacing
            queued -= count
            queued += 1
            if now>=last+spacing or queued>CAPACITY:
                queued -= 1
                last = now
        reserve = available_ns(last,queued,spacing,now,resume)
        selected = choose(offers,now,reserve)
        if selected:
            return dict(row=selected["row"],word=index+1,now=now,queued=queued,reserve_ns=reserve,
                        projected_work_ns=selected["whole"],projected_ttft_slack_ns=selected["due"]-now-selected["prefill"])
    return None


def main(output):
    from elastic_block_report import read_log, sha

    manifest=Path("evidence/207/trace-prompts.json")
    floor_file=Path("evidence/207/ouro-prefill-deadline-bound.json")
    base_file=Path("evidence/207/ouro-edf-stretch2.jsonl")
    exposure=Path("evidence/215/arrival-opportunities.json")
    raw=read_log(base_file)
    panel=next(r for r in json.loads(exposure.read_bytes())["panels"] if r["source"]==str(base_file))
    if panel["sha256"]!=sha(base_file) or raw[0]["manifest_sha256"]!=sha(manifest):
        raise ValueError("unexpected measured population")
    rows={r["row"]:r for r in json.loads(manifest.read_bytes())["requests"]}
    schema=next(p["deadline_table"] for p in json.loads(floor_file.read_bytes())["panels"] if p["model"]=="ouro")
    table={(r["depth"],r["upper"],r["slo"]):r for r in schema}
    served=[r for r in raw if r["kind"]=="served"]
    arrivals={r["row"]:r for r in raw if r["kind"]=="arrival"}
    def offer(idx):
        pre,whole,cell=cost(rows[idx],"ouro",table)
        a=arrivals[idx]
        assert a["external_ns"]+cell["ttft_ns"]==a["ttft_due_ns"]
        return dict(row=idx,arrival=a["external_ns"],due=a["ttft_due_ns"],prefill=pre,whole=whole)
    details,online=[],[]
    for i,stream in enumerate(served):
        if not stream["slo_pass"]:
            continue
        rid=stream["row"]
        successor=served[i+1] if i+1<len(served) else None
        next_start=successor["start_ns"] if successor else None
        for exposure_row in panel["rejected_whole_ttft_inside_successful_delivery_span"]:
            if exposure_row["successful_resident"]!=rid:
                continue
            o=offer(exposure_row["incoming"])
            caps=capacities(stream,o,next_start)
            details.append(dict(incumbent=rid,**o,floor=exposure_row["input_core_floor_ns"],caps=caps,
                                next_start=next_start))
        # Apply the rule to ALL subsequent arrivals, including TTFTs extending past the resident.
        pool=[offer(idx) for idx in arrivals if arrivals[idx]["external_ns"]>stream["external_ns"]
              and (successor is None or arrivals[idx]["external_ns"]<successor["external_ns"])]
        d=cost(rows[rid],"ouro",table)
        resume=(d[1]-d[0])//max(1,rows[rid]["output_budget"]-1)
        online.append(dict(incumbent=rid,pool=[o["row"] for o in pool],next_start=next_start,
                           selected=replay(stream,pool,resume)))
    summary={}
    for mode in ("uncut_immediate","uncut_buffered","split","uncut_immediate_drain","uncut_buffered_drain","split_drain"):
        available=[r for r in details if not mode.endswith("drain") or r["next_start"] is not None]
        def room(r):
            return r["caps"].get(mode,{}).get("ns",-1)
        summary[mode]=dict(offers=len(available),
                           fit_physical_floor=sum(Fraction(r["floor"])<=room(r) for r in available),
                           fit_development_prefill=sum(r["prefill"]<=room(r) for r in available))
    for mode in ("uncut_immediate_whole","uncut_buffered_whole","uncut_buffered_whole_drain"):
        available=[r for r in details if not mode.endswith("drain") or r["next_start"] is not None]
        summary[mode]=dict(offers=len(available),fit_development_whole=sum(
            r["whole"]<=r["caps"].get(mode,{}).get("ns",-1) for r in available))
    output.write_text(json.dumps(dict(sources={str(p):sha(p) for p in (manifest,floor_file,base_file,exposure)},
                                summary=summary,offers=details,online=online),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
