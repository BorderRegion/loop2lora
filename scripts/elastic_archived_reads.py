"""Find real intervals where a native CDB root quartet and an intermediate-check arm did the same Core work."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from elastic_block_report import read_log, sha
from elastic_copy_entry import audit_service


def cycles(ticks,stamps):
    committed = [0 for _ in stamps]
    starts = []
    for tick in ticks:
        starts.append(tuple(committed))
        for s,i in tick["final"]:
            if i!=committed[s]:
                raise ValueError("native timing landmark out of order")
            committed[s]+=1
    matches = {}
    for k in range(len(ticks)-3):
        group=ticks[k:k+4]
        subjects=[(s,i) for s,_,i in group[0]["rows"]]
        if not subjects or len(set(s for s,_ in subjects))!=len(subjects):
            continue
        if any(starts[k][s]!=i for s,i in subjects):
            continue
        if any(t["rows"]!=[(s,v,i) for s,i in subjects] for v,t in enumerate(group)):
            continue
        if group[-1]["final"]!=subjects:
            continue
        previous=ticks[k-1] if k else None
        if previous is not None:
            if not previous["final"] or not previous["last_read_final"]:
                continue
            anchor = previous["final"][-1]
            start_ns = stamps[anchor[0]][anchor[1]]
        else:
            anchor = (-1,-1)
            start_ns = 0
        last=subjects[-1]
        stop_ns=stamps[last[0]][last[1]]
        shape=tuple(tuple(t["widths"]) for t in group)
        key=(anchor,tuple(subjects),shape)
        if key in matches:
            raise ValueError("duplicated native quartet")
        matches[key]=(stop_ns-start_ns,sum(t["reads"] for t in group))
    return matches


def tail_records(path):
    data=[json.loads(s) for s in gzip.decompress(path.read_bytes()).splitlines()]
    groups={r["index"]:r for r in data if r["kind"]=="group"}
    arms=[r for r in data if r["kind"]=="arm"]
    for r in arms:
        if r["audit"]:
            continue
        d,w=r["proposal_depth"],r["window"]
        g=groups[r["group"]]
        audit=next(a for a in arms if a["audit"] and (a["group"],a["proposal_depth"],a["window"])==(r["group"],d,w))
        if audit["failures"] or r["failures"] or any(c["words"]!=ref["words"] for a in (r,audit)
                for c,ref in zip(a["lanes"],g["reference"],strict=True)):
            raise ValueError("pending native word/logit/KV check")
        ticks=[]
        for t in r["ticks"]:
            rows=[(s,v,pos-g["lengths"][s]) for s,v,pos in t["rows"]]
            final=[(s,pos-g["lengths"][s]) for s,pos,_,_ in t["commits"]]
            # In the measured source speculative nodes follow their owner. If the last
            # terminal rejects, later positions of that same owner are invalid immediately.
            clean=False
            if final:
                s,pos,word,guess=t["commits"][-1]
                idx=rows.index((s,3,pos-g["lengths"][s]))
                clean=(idx==len(rows)-1 or
                       (guess is not None and guess!=word and all(a==s for a,_,_ in rows[idx+1:])))
            ticks.append(dict(rows=rows,final=final,widths=t["physical_widths"],last_read_final=clean,
                              reads=sum(v==d-1 for _,v,_ in rows) if w else 0))
        stamps=[[round(ms*1e6) for ms in c["committed_ms"][1:]] for c in r["lanes"]]
        yield r["group"],f"d{d}w{w}",w==0,cycles(ticks,stamps),r["capture_ms_in_arm"]


def pack_records(path):
    data=read_log(path)
    refs=[r for r in data if r["kind"]=="reference"]
    for i,r in enumerate(data):
        if r["kind"]!="service":
            continue
        audit_service(data,i,refs)
        ticks=[]
        for t in r["ticks"]:
            final=[(s,j) for s,v,j,_,_ in t["readouts"] if v==3]
            ticks.append(dict(rows=[tuple(z) for z in t["rows"]],final=final,widths=t["physical_widths"],
                              reads=sum(v<3 for _,v,*_ in t["readouts"]),
                              last_read_final=bool(final and t["readouts"][-1][1]==3)))
        stamps=[c["deliveries_ns"] for c in r["clients"]]
        yield r["order"],f'{r["policy"]}{r["shallow_width"]}',r["policy"]=="cdb",cycles(ticks,stamps),r["capture_ms"]


def main(args):
    out=[]
    for p in args.logs:
        cases=defaultdict(list)
        for group,*row in (tail_records(p) if p.suffix==".gz" else pack_records(p)):
            cases[group].append(row)
        observations=[]
        total=0
        for group,arms in cases.items():
            _,_,base,cold=next(a for a in arms if a[1])
            total+=len(base)
            for label,ordinary,other,arm_cold in arms:
                if ordinary:
                    continue
                for key in sorted(base.keys() & other.keys()):
                    base_ns,no_reads=base[key]
                    ns,reads=other[key]
                    if no_reads or not reads:
                        continue
                    observations.append(dict(group=group,policy=label,start=key[0],roots=key[1],widths=key[2],
                                             intermediate_reads=reads,ordinary_ns=base_ns,checked_ns=ns,
                                             delta_ns=ns-base_ns,
                                             capture_inside_arm_ms=[cold,arm_cold]))
        keys={(r["group"],tuple(r["start"]),tuple(r["roots"]),tuple(r["widths"])) for r in observations}
        deltas=[r["delta_ns"] for r in observations]
        out.append(dict(file=str(p),sha256=sha(p),ordinary_quartets=total,distinct_matched_native_intervals=len(keys),
                        observations=observations,delta_ns_min_median_max=[min(deltas),median(deltas),max(deltas)]
                        if deltas else None))
    args.output.write_text(json.dumps(dict(results=out,scope="Within the same process, cohort, original prefix "
                                          "and verification landmarks; host and graph work remain included. "
                                          "Multiple policies may match the same native interval."),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    args=p.parse_args()
    main(args)
