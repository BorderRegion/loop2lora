"""Certify request-count exclusions with release-dependent prices for work, visits and prefill."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest, gold, lane
from elastic_arrival_schedule import PAID, PREFILL, costs, prefill_prices


NS = 10**9
SCALE = 10**12


def frontier_spans(offer,entry,count,k,source,probe):
    # A third unverified position cannot enter a two-position live window until the
    # oldest full-depth result is ready. Give every successful proposal its earliest read.
    starts=[]
    for i in range(count):
        if i==0:
            start=0
        else:
            step=0 if source=="given" else 1
            if source!="given" and i-1<len(entry["reads"]):
                choices=entry["reads"][i-1]
                target=entry["words"][i]
                step=(choices.index(target)+1 if probe is None else
                      probe if choices[probe-1]==target else offer.depth)
            start=starts[-1]+step
        if i>=k:
            start=max(start,starts[i-k]+offer.depth)
        starts.append(start)
    return [0]+[s+offer.depth for s in starts]


def requirements(offers,end,known,source,pref,k=None,probe=None):
    result=[]
    for o in offers:
        dues,heights=lane(o,end,known[o.row],"early",source)
        if k is not None:
            heights=frontier_spans(o,known[o.row],len(dues),k,source,probe)
        result.append(dict(row=o.row,release=o.release,first=o.first_due,
                           due=dues[-1] if dues else o.first_due,work=o.depth*len(dues),
                           span=heights[-1],prefill=pref[o.row]))
    return result


def epochs(rows):
    times=sorted({t for r in rows for t in (r["release"],r["first"],r["due"])})
    return [(v-u,[i for i,r in enumerate(rows) if r["release"]<=u<v<=r["due"] and r["work"]],
              [i for i,r in enumerate(rows) if r["release"]<=u<v<=r["first"] and r["prefill"]])
            for u,v in zip(times,times[1:])]


def useful_slots(work,span,indices,k):
    # The first cell in a request earns its participation credit. Later cells earn work alone.
    slots=[(work[i]+span[i],i) for i in indices]
    for i in indices:
        slots.extend([(work[i],i)]*(k-1))
    return sorted(slots,reverse=True)[:64]


def milestone_slots(rows,work,span,indices,k):
    grouped={}
    for i in indices:
        grouped.setdefault(rows[i]["row"],[]).append(i)
    slots=[]
    for members in grouped.values():
        group=tuple(members)
        a=sum(work[i] for i in group)
        slots.append((a+sum(span[i] for i in group),group))
        slots.extend([(a,group)]*(k-1))
    return sorted(slots,reverse=True)[:64]


def check(rows,ep,k,prices,weights):
    work,span,pref=weights
    if any(x<0 for w in weights for x in w):
        raise ValueError("certificate weights must be nonnegative")
    demand=sum(a*r["work"]+b*r["span"]+Fraction(c*r["prefill"],NS)
               for r,a,b,c in zip(rows,work,span,pref,strict=True))
    supply=Fraction(0)
    for duration,active,pre in ep:
        rate=Fraction(max((pref[i] for i in pre),default=0),NS)
        total=0
        for w,(val,_) in enumerate(milestone_slots(rows,work,span,active,k),1):
            total+=val
            rate=max(rate,Fraction(total,prices[w]))
        supply+=duration*rate
    return demand,supply


def separator(rows,k,prices):
    import numpy as np
    from scipy.optimize import linprog
    n=len(rows)
    ep=epochs(rows)
    v=3*n+len(ep)
    matrix=[]
    rhs=[]
    added=set()
    def add(items,bound):
        vector=np.zeros(v)
        for i,val in items:
            vector[i]+=val
        matrix.append(vector)
        rhs.append(bound)
    def pattern(e,counts):
        key=e,tuple(sorted(counts.items()))
        if key in added:
            return
        added.add(key)
        w=sum(counts.values())
        add([(i,c) for group,c in counts.items() for i in group]
            +[(i+n,1) for group in counts for i in group]+[(3*n+e,-prices[w]/NS)],0)
    for e,(_,active,prefills) in enumerate(ep):
        members={}
        for i in active:
            members.setdefault(rows[i]["row"],[]).append(i)
        for group in members.values():
            pattern(e,{tuple(group):1})
        for i in prefills:
            add([(2*n+i,1),(3*n+e,-1)],0)
    scale=sum(d[0] for d in ep)/NS
    add([(3*n+i,dur/NS) for i,(dur,_,_) in enumerate(ep)],scale)
    obj=-np.array([r["work"] for r in rows]+[r["span"] for r in rows]+
                  [r["prefill"]/NS for r in rows]+[0]*len(ep))
    for _ in range(45):
        solution=linprog(obj,A_ub=matrix,b_ub=rhs,bounds=(0,None),method="highs")
        if not solution.success:
            raise RuntimeError(solution.message)
        x=solution.x
        weights=[[max(0,round(val*SCALE)) for val in group] for group in (x[:n],x[n:2*n],x[2*n:3*n])]
        demand,supply=check(rows,ep,k,prices,weights)
        if demand>supply:
            return dict(rows=[r["row"] for r in rows],weights=weights,demand=str(demand),supply=str(supply))
        before=len(added)
        for e,(_,active,_) in enumerate(ep):
            counts={}
            value=0.
            for w,(reward,group) in enumerate(milestone_slots(rows,x[:n],x[n:2*n],active,k),1):
                counts[group]=counts.get(group,0)+1
                value+=reward
                if value>x[3*n+e]*prices[w]/NS+1e-8:
                    pattern(e,counts)
        if len(added)==before:
            break
    return None


def count(rows,k,prices,old):
    previous=[set(v["rows"]) for v in old["minimal_exclusions"]]
    certs=[]
    for size in range(old["max_requests"],0,-1):
        possible=[]
        for rest in combinations(rows[1:],size-1):
            pack=[rows[0],*rest]
            members={r["row"] for r in pack}
            if any(b<=members for b in previous):
                continue
            cert=separator(pack,k,prices)
            if cert:
                certs.append(cert)
                previous.append(members)
            else:
                possible.append(sorted(members))
        if possible:
            return dict(max_requests=size,maximum_candidate_sets=possible,certificates=certs)
    return dict(max_requests=0,maximum_candidate_sets=[],certificates=certs)


def main(args):
    offers,end,estimates,prices,_=costs()
    known=gold(args.logs)
    base=json.loads(args.envelope.read_bytes())
    output={}
    for label in ("free","dev","paid_guest"):
        pref=prefill_prices(label,estimates)
        output[label]={}
        for case,source,k,live,probe in (
                ("native_1","native",1,False,None),("shallow_2","shallow",2,False,None),
                ("given_2","given",2,False,None),("shallow_4","shallow",4,False,None),
                ("given_4","given",4,False,None),("given_64","given",64,False,None),
                ("live_shallow_2","shallow",2,True,None),("live_given_2","given",2,True,None),
                ("live_shallow_3","shallow",3,True,None),
                ("live_shallow_4","shallow",4,True,None),
                ("live_read1_2","shallow",2,True,1),("live_read2_2","shallow",2,True,2),
                ("live_read3_2","shallow",2,True,3)):
            rows=requirements(offers,end,known,source,pref,k if live else None,probe)
            base_case=f"{source}_{4 if k==3 else k}"
            output[label][case]=count(rows,k,prices,base["panels"]["early"][base_case])
            output[label][case]["base_case"]=base_case
            print(label,case,output[label][case]["max_requests"],len(output[label][case]["certificates"]),flush=True)
    doc=dict(sources={str(p):digest(p) for p in [args.envelope,PREFILL,PAID,*args.logs]},panels=output,
             scope="Exact rational separation of a necessary condition. All previously observed native prefixes "
                   "are compulsory even where EOS is censored. Each time interval grants every arrived request "
                   "its window of useful cells, including free optional probes. Structured prefill is serial "
                   "with decode in the development price model and divisible up to first receipt.")
    args.output.write_text(json.dumps(doc,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","envelope"):
        p.add_argument(name,type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    main(p.parse_args())
