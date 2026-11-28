"""Charge the verified second position and a separate draft at the first impossible native deadline."""
import argparse
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_matched_prefix import INF,solve
from elastic_matched_prices import matched
from elastic_source_program import fee


def partitions(n):
    if not n:
        yield ()
    for w in (1,2):
        if w<=n:
            for rest in partitions(n-w):
                yield (w,)+rest


def program(p,r,parts,body,heads):
    o=p.by[r]
    out=[]
    index=0
    for w in parts:
        if w==2:
            price=fee(p.profiles,[o.prompt+index],"2048_tail") if body=="public" else body
            out.append((0,heads,INF,price))
        due=o.first_due+(index+1)*o.gap
        for k in range(1,o.depth+1):
            out.append((w,w if k==o.depth else 0,due if k==o.depth else INF,0))
        index+=w
    return np.asarray(out,dtype=np.int64).reshape(-1,4)


def main(critical,cutoff,lib,output):
    evidence=json.loads(critical.read_bytes())
    stage=json.loads(cutoff.read_bytes())
    _,p,_,_=matched()
    end=stage["first_impossible_event_ns"]
    driver,successors=stage["trigger"][0]
    rows=sorted(map(int,stage["successors_at_event"]))
    assert rows[0]==driver
    order=evidence["order"]
    required={r for r in order if p.by[r].first_due<=end} | {
        int(r) for r,n in stage["successors_at_event"].items() if n}
    calendar=order[:max(order.index(r) for r in required)+1]
    other=[program(p,r,[1]*stage["successors_at_event"][str(r)],0,0) for r in rows[1:]]

    def tested(t,price=0,heads=0,mix=False):
        seq=[program(p,driver,t,price,heads),*other]
        return solve(lib,p,calendar,rows,seq,mix)

    all_blocks=list(partitions(successors))
    at_zero={t:tested(t)["possible"] for t in all_blocks}
    min_guesses=min((t.count(2) for t in all_blocks if at_zero[t]),default=None)
    offers={}
    best={}
    for t in all_blocks:
        if not at_zero[t] or t.count(2)!=min_guesses:
            continue
        key="".join(map(str,t))
        offers[key]={}
        for name,mix in (("split",False),("mixed",True)):
            lo,hi=0,end-p.by[driver].release+1
            assert not tested(t,hi,mix=mix)["possible"]
            while hi-lo>1:
                mid=(hi+lo)//2
                if tested(t,mid,mix=mix)["possible"]:
                    lo=mid
                else:
                    hi=mid
            feasible=tested(t,lo,mix=mix)
            assert feasible["possible"] and not tested(t,hi,mix=mix)["possible"]
            public=tested(t,"public",13,mix)
            offers[key][name]=dict(maximum_body_with_no_readout_ns=lo,public_first_price_fits=public["possible"])
            if name not in best or best[name]["maximum_ns"]<lo:
                best[name]=dict(tiling=key,maximum_ns=lo,at_maximum=feasible)
    public_counts={}
    # A larger number of perfect predictions might help even if the minimal pattern cannot pay their price.
    for name,mix in (("split",False),("mixed",True)):
        affordable=[]
        for t in all_blocks:
            if at_zero[t] and tested(t,"public",13,mix)["possible"]:
                affordable.append("".join(map(str,t)))
        public_counts[name]=affordable
    def needs(tiling):
        index=pattern=0
        for w in map(int,tiling):
            if w==2:
                pattern|=1<<index
            index+=w
        return pattern
    decisive={}
    feasible={}
    for name,tilings in public_counts.items():
        required={needs(t) for t in tilings}
        feasible[name]={b for b in range(1<<(successors-1)) if any((b&k)==k for k in required)}
        minimal=sorted(k for k in required if not any(h!=k and (h&k)==h for h in required))
        decisive[name]=dict(patterns=len(feasible[name]),minimum_correct_anchor_sets=[
            [i for i in range(successors-1) if k&(1<<i)] for k in minimal])
    assert feasible["split"]<=feasible["mixed"]
    unique=sorted(feasible["mixed"]-feasible["split"])
    exclusive_examples={}
    for pattern in unique:
        if any((pattern&k)==k and pattern!=k for k in unique):
            continue
        tiling=next(t for t in public_counts["mixed"] if needs(t)&pattern==needs(t))
        exclusive_examples[str(pattern)]=dict(correct_anchors=[i for i in range(successors-1) if pattern&(1<<i)],
                                              tiling=tiling,clock=tested(tuple(map(int,tiling)),"public",13,True))
    with output.open("x") as f:
        json.dump(dict(parent=digest(cutoff),driver=driver,deadline_ns=end,mandatory_prefills=calendar,
                       other_successors={r:stage["successors_at_event"][str(r)] for r in rows[1:]},
                       all_zero_price={"".join(map(str,t)):ok for t,ok in at_zero.items()},
                       minimum_correct_purchases=min_guesses,minimum_schedules=offers,best=best,
                       public_body_ns=fee(p.profiles,[p.by[driver].prompt],"2048_tail"),public_head_ns=p.head[13],
                       public_price_fitting_tilings=public_counts,
                       matched_accuracy_patterns=decisive,only_mixed_patterns=len(unique),
                       minimal_only_mixed=exclusive_examples,
                       scope="All cuts and purchases are known in advance. A purchase supplies one correct next input "
                             "and its two full-depth target positions and heads are paid. Constant-body thresholds "
                             "omit the draft readout; public pricing charges the entire 13-position draft and readout. "
                             "Mixed hides at most the smaller Core body and pools the heads. Four other decoders and "
                             "all continuation after the first conflicting deadline are free."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("critical","cutoff","lib","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    main(args.critical,args.cutoff,args.lib,args.output)
