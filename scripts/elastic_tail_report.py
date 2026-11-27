"""Compare paired native-verified service arms and attribute long intervals to observed rollbacks."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import product
import json
from math import ceil
from pathlib import Path

import numpy as np


def quantile(values, q):
    return np.quantile(values,q,method="inverted_cdf")


def panel(path, draws):
    payload=path.read_bytes()
    raw=gzip.decompress(payload) if path.suffix==".gz" else payload
    records=[json.loads(s) for s in raw.splitlines()]
    header=records[0]
    if header["kind"]!="setup":
        raise ValueError("missing service setup")
    policies=[tuple(x) for x in header["policies"]]
    groups={}
    for r in records:
        if r["kind"]=="group":
            groups[r["index"]]=dict(block=r["block"],meta=r,arms={})
        if r["kind"]=="arm":
            if r["failures"] or not all(l["words_match"] for l in r["lanes"]):
                raise ValueError(f"numerical failure in {path.name} group {r['group']}")
            key=(r["proposal_depth"],r["window"],r["audit"])
            groups[r["group"]]["arms"][key]=r
    required={(d,w,a) for d,w in policies for a in (True,False)}
    full=[i for i,g in groups.items() if set(g["arms"])==required]
    blocks=[[i for i in full if groups[i]["block"]==b] for b in range(3)]
    if not all(blocks):
        raise ValueError("missing complete timing blocks")
    clocks={}
    for i in full:
        for d,w in policies:
            arm=groups[i]["arms"][d,w,False]
            reference=groups[i]["meta"]["reference"]
            for lane,gold in zip(arm["lanes"],reference,strict=True):
                if lane["words"]!=gold["words"] or len(gold["kv"])!=len(lane["itl_ms"]):
                    raise ValueError("arms did not deliver the same native suffix")
            clocks[i,d,w]=np.array([v for l in arm["lanes"] for v in l["itl_ms"]])

    def all_gaps(indices, policy):
        return np.concatenate([clocks[(i,*policy)] for i in indices])

    def ratios(indices):
        q=quantile(all_gaps(indices,policies[0]),.95)
        return [q/quantile(all_gaps(indices,p),.95) for p in policies]

    rng=np.random.default_rng(20742)
    draws_by_group=np.array([ratios([i for block in blocks for i in rng.choice(block,len(block),replace=True)])
                             for _ in range(draws)])
    draws_by_block=np.array([ratios([i for b in choice for i in blocks[b]])
                             for choice in product(range(3),repeat=3)])
    spread=.025/(len(policies)-1)
    limit=quantile(all_gaps(full,policies[0]),.95)/1.5
    report=[]
    for j,(d,w) in enumerate(policies):
        gaps=all_gaps(full,(d,w))
        issues=Counter()
        categories=defaultdict(list)
        time_ms=work=read=wasted=0
        for i in full:
            arms=groups[i]["arms"]
            timed=arms[d,w,False]
            time_ms+=timed["elapsed_ms"]
            work+=timed["core_rows"]
            read+=timed["head_reads"]
            wasted+=sum(l["discarded_core_rows"] for l in timed["lanes"])
            for obs in arms[d,w,True].get("issued_proposals",[]):
                band="low" if obs["margin"]<=.5 else "high" if obs["margin"]>2 else "middle"
                issues[band,obs["outcome"]]+=1
            commits=defaultdict(list)
            for tick in timed["ticks"]:
                for slot,_,word,guess in tick["commits"]:
                    commits[slot].append((word,guess))
            for slot,lane in enumerate(timed["lanes"]):
                prior="first"
                for dt,(word,guess) in zip(lane["itl_ms"],commits[slot],strict=True):
                    categories[prior].append(dt)
                    prior="after_rejection" if guess is not None and guess!=word else "other"
        report.append(dict(proposal=d,window=w,intervals=len(gaps),p50_ms=float(np.median(gaps)),
                           p95_ms=float(quantile(gaps,.95)),max_ms=float(max(gaps)),tok_s=len(gaps)*1000/time_ms,
                           p95_cdb_over_arm=float(ratios(full)[j]),
                           paired_group_95=quantile(draws_by_group[:,j],[.025,.975]).tolist(),
                           bonferroni_group_interval=quantile(draws_by_group[:,j],[spread,1-spread]).tolist(),
                           paired_three_block_95=quantile(draws_by_block[:,j],[.025,.975]).tolist(),
                           measured_core_rows=work,head_reads=read,discarded_core_rows=wasted,
                           issued_by_margin={b:{out:issues[b,out] for out in ("accepted","rejected","discarded")}
                                             for b in ("low","middle","high")} if w else {},
                           gaps_by_preceding_event={key:dict(count=len(vals),above_gate_ms=int(np.sum(np.array(vals)>limit)),
                                                           p95_ms=float(quantile(vals,.95)))
                                                    for key,vals in categories.items()}))
    return dict(source=path.name,sha256=hashlib.sha256(payload).hexdigest(),concurrency=header["concurrency"],
                complete_process=records[-1]["kind"]=="complete",planned_groups=len(header["group_rows"]),
                complete_groups=full,distinct_requests=sum(len(groups[i]["meta"]["rows"]) for i in full),
                timing_blocks=blocks,target_p95_ms=limit,
                max_intervals_over_target_for_95pct=int(len(all_gaps(full,policies[0]))-
                                                         ceil(.95*len(all_gaps(full,policies[0])))),
                arms=report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("traces",type=Path,nargs="+")
    p.add_argument("--draws",type=int,default=2000)
    args=p.parse_args()
    result=[panel(path,args.draws) for path in args.traces]
    with args.output.open("x") as f:
        json.dump(dict(quantile="nearest rank p95 of pooled delivered intervals; per-request clocks",
                       uncertainty="paired whole-cohort resampling within three interleaved time blocks; "
                                   "also report all 27 draws of whole blocks and across-arm Bonferroni intervals",
                       draws=args.draws,panels=result),f,allow_nan=False,indent=2)
        f.write("\n")
