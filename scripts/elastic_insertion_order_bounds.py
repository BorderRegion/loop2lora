"""Exclude additional clients under arbitrary reordering using each feasible order's prefill windows."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elastic_arrival_envelope import digest
from elastic_insertion_clock import PANELS, Panel, inputs
from elastic_insertion_reorder import prefill_orders
from elastic_whole_inputs import outcome
from elastic_whole_tight import critical_prefix


PPM=10**6


def prefill_windows(order,by,pref):
    earliest={}
    t=0
    for r in order:
        start=max(t,by[r].release)
        t=start+pref[r]
        earliest[r]=(start,t)
    latest={}
    t=10**23
    for r in reversed(order):
        end=min(t,by[r].first_due)
        t=end-pref[r]
        latest[r]=(t,end)
        assert t>=earliest[r][0]
    return earliest,latest


@lru_cache(maxsize=1024)
def pinned(depth,n,core,width):
    if width==1:
        return tuple(j*depth*core[1] for j in range(n))
    # The same relaxation used in E222, giving at most min(j,13) useful
    # positions in a dispatch before the j-th successor can have been verified.
    assert width==13
    return tuple(critical_prefix(SimpleNamespace(depth=depth),n,core))


def interval_need(offer,prefix,earliest_end,start,end):
    v=np.asarray(prefix,dtype=np.int64)
    assert np.all(np.diff(v)>=0) and np.all(np.diff(v)<=offer.gap)
    j=np.clip((end-offer.first_due)//offer.gap,0,len(v)-1)
    k=np.minimum(j+1,len(v)-1)
    need=np.maximum(v[j]-np.maximum(0,offer.first_due+j*offer.gap-end),
                    v[k]-np.maximum(0,offer.first_due+k*offer.gap-end))
    return np.maximum(0,need-np.maximum(0,start-earliest_end))


def order_cut(p,order,sz,width):
    earliest,latest=prefill_windows(order,p.by,p.pref)
    starts={0}
    ends=set()
    for r in order:
        o=p.by[r]
        stamps={*earliest[r],*latest[r],o.release,o.first_due}
        starts.update(stamps)
        ends.update(stamps)
        # Sampled intervals give valid exclusions. A survivor may have other binding intervals.
        for j in (1,2,4,8,16,31,(sz[r]-1)//2,sz[r]-1):
            if j<sz[r]:
                ends.add(o.first_due+j*o.gap)
    a,b=np.array([(a0,b0) for a0 in sorted(starts) for b0 in sorted(ends) if a0<b0],dtype=np.int64).T
    unit=min(p.core[w]//w for w in range(1,width+1))
    prefill=np.zeros_like(a)
    private,individual=[],[]
    for r in order:
        o=p.by[r]
        overlap=lambda t: np.maximum(0,np.minimum(b,t[1])-np.maximum(a,t[0]))
        prefill+=np.minimum(overlap(earliest[r]),overlap(latest[r]))
        private.append(interval_need(o,np.arange(sz[r])*o.depth*unit,earliest[r][1],a,b))
        individual.append(interval_need(o,pinned(o.depth,sz[r],tuple(p.core),width),earliest[r][1],a,b))
    supply=b-a-prefill
    private=np.asarray(private)
    pin=np.asarray(individual)
    sorted_by_need=np.argsort(-private,axis=0,kind="stable")
    demands=np.take_along_axis(private,sorted_by_need,axis=0).cumsum(axis=0)
    def result(ix,selected,need,rate,kind):
        return dict(kind=kind,interval=[int(a[ix]),int(b[ix])],pinned=[order[j] for j in selected],
                    prefill_ns=int(prefill[ix]),demand_ns=int(need),rate_ppm=rate,
                    excess_scaled=int(need)*PPM-int(supply[ix])*rate)
    gap=pin-supply
    j,ix=map(int,np.unravel_index(gap.argmax(),gap.shape))
    if gap[j,ix]>0:
        return result(ix,[j],pin[j,ix],PPM,"sequential")
    for m,need in enumerate(demands,1):
        rate=max((w*unit*PPM+p.core[w]-1)//p.core[w] for w in range(1,min(64,m*width)+1))
        excess=need*PPM-supply*rate
        ix=int(np.argmax(excess))
        if excess[ix]>0:
            return result(ix,sorted_by_need[:m,ix],need[ix],int(rate),"aggregate")
    return None


def main(clock,output):
    shared=inputs()
    panels={}
    for name in PANELS:
        p=Panel(name,shared)
        result={}
        for o in p.offers:
            if o.row in p.admitted:
                continue
            group=p.protected|{o.row}
            orders=list(prefill_orders(group,p.by,p.pref))
            study={"orders":orders,"worlds":{}}
            for world in ("earliest","cap"):
                sz={r:outcome(p.by[r],p.refs,world) for r in group}
                cuts={}
                for width in (1,13):
                    cuts[width]=[order_cut(p,order,sz,width) for order in orders]
                study["worlds"][world]=cuts
            result[o.row]=study
        panels[name]=result
    with output.open("x") as f:
        json.dump(dict(source=digest(clock),panels=panels,scope="Arbitrary new incumbent timing, batches and "
                       "all feasible nonpreemptible prefill orders. Previously failed requests cost zero. "
                       "Only mandatory target work is charged. Width 1 is native, width 13 grants perfect futures. "
                       "A null cut records an unresolved order."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clock",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.clock,args.output)
