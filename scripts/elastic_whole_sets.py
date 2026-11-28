"""Test integer admission sets at their own time-dependent private-service capacity."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_whole_bound import PPM, concurrency, endpoints, interval_work, make_constraints, private_prefix
from elastic_whole_inputs import data, full_window, prices


def main(folder,output):
    refs,tapes,core,_,profiles,obs,_=data()
    os=[o for o in full_window(2,20) if o.row in tapes]
    pref=prices(os,obs,"paid")
    n={o.row:len(refs[o.row]["words"]) for o in os}
    eligible=[i for i,o in enumerate(os) if o.release+pref[o.row]<=o.first_due]
    start,end=endpoints(os,n,pref)
    points=np.unique(np.concatenate((start,end)))
    # Use compact point indices instead of using absolute nanoseconds as array indices.
    ia,ib=np.searchsorted(points,start),np.searchsorted(points,end)
    ev=points[:-1]
    open_decode=np.array([(ev>=o.release+pref[o.row])&(ev<o.first_due+(n[o.row]-1)*o.gap) for o in os])
    open_prefill=np.array([(ev>=o.release)&(ev<o.first_due) for o in os])
    base,limits,labels,_=make_constraints(os,n,pref,refs,tapes,core,profiles["fastest"],"mix")
    rates,bodies={},{}
    for mode in ("given","mix"):
        private={o.row:private_prefix(o,n[o.row],refs[o.row],tapes[o.row],core,profiles["fastest"],mode) for o in os}
        pre,bodies[mode]=interval_work(os,pref,private,start,end)
        rates[mode]=np.asarray(concurrency(core,profiles["fastest"],mode,len(os)))
        rates[mode][0]=0
        assert int(points[-1])*int(rates[mode][-1])<2**63
        assert sum(v[-1]*PPM+pref[r]*int(rates[mode][3]) for r,v in private.items())<2**63
    def assess(selection):
        idx=list(selection)
        total=base[:,idx].sum(axis=1)
        i=int(np.argmax(total-limits))
        if total[i]>limits[i]:
            return dict(basic=labels[i],required=int(total[i]),supply=int(limits[i]))
        widths=[idx,[i for i in idx if 14119<=os[i].row<=14131],
                [i for i in idx if os[i].gap<300_000_000]]
        prompt=pre[:,idx].sum(axis=1)
        pre_open=open_prefill[idx].any(axis=0)
        for mode,ratio in rates.items():
            for group in dict.fromkeys(tuple(g) for g in widths if g):
                work=bodies[mode][:,list(group)].sum(axis=1)*PPM
                history=ratio[open_decode[list(group)].sum(axis=0)]
                for rate in (PPM,int(ratio[2]),int(ratio[3]),0):
                    clock=np.maximum(history,rate*pre_open)
                    accumulated=np.concatenate(([0],np.cumsum(np.diff(points)*clock)))
                    supply=accumulated[ib]-accumulated[ia]
                    demand=work+prompt*rate
                    i=int(np.argmax(demand-supply))
                    if demand[i]>supply[i]:
                        return dict(interval=[int(start[i]),int(end[i])],pinned=[os[j].row for j in group],
                                    tariff=mode,prefill_rate=rate,required=int(demand[i]),supply=int(supply[i]))
        return None
    src=folder/"tight.json"
    k0=json.loads(src.read_bytes())["panels"]["q2/x20/known/paid/cap/mix"]["upper"]
    studies={}
    for k in range(k0,11,-1):
        successes=[]
        certificates=[]
        for group in combinations(eligible,k):
            ids=[os[i].row for i in group]
            cert=assess(group)
            if cert:
                certificates.append(dict(rows=ids,**cert))
            else:
                successes.append(ids)
        studies[k]=dict(certificates=certificates,surviving=successes)
        if successes:
            break
    with output.open("x") as f:
        json.dump(dict(source=digest(src),singleton_ineligible=[o.row for i,o in enumerate(os) if i not in eligible],
                       candidates=studies,private_rate_ppm={m:list(map(int,r)) for m,r in rates.items()},
                       upper=k if successes else k-1,
                       scope="All integer groups at each tested size. In an epoch, a unit of paid private "
                             "decode or exclusive prefill earns at most the larger of the two rates. Every "
                             "member must still meet every actual word deadline. Nonexcluded sets need a witness."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.folder,args.output)
