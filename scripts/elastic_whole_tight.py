"""Pin a stream's sequential validation against all prefills; certify nonpreemptible prefill covers."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from elastic_whole_bound import PPM, concurrency, endpoints, interval_work, make_constraints, pack, private_prefix
from elastic_whole_inputs import data, full_window, outcome, prices


def critical_prefix(o,n,core):
    # Across its first j successors, this lane has R*j verified cells and <=min(j,13)
    # useful cells in a dispatch. Ignore all edges between those cells.
    result=[0]*n
    for w in range(1,min(13,n-1)+1):
        last=n-1 if w==13 else w
        t=[0]
        for amount in range(1,o.depth*last+1):
            t.append(min(t[amount-k]+core[k] for k in range(1,min(w,amount)+1)))
        for j in range(w,last+1):
            result[j]=t[o.depth*j]
    return result


def prefills(group,pref):
    n=len(group)
    never=1+max(o.first_due for o in group)
    earliest=[0]+[never]*((1<<n)-1)
    best=0
    for mask,t in enumerate(earliest):
        if t==never:
            continue
        best=max(best,mask.bit_count())
        free=(len(earliest)-1)^mask
        while free:
            bit=free & -free
            j=bit.bit_length()-1
            o=group[j]
            finish=max(t,o.release)+pref[o.row]
            if finish<=o.first_due and finish<earliest[mask|bit]:
                earliest[mask|bit]=finish
            free-=bit
    return best


def prefill_cuts(offers,pref):
    # Connected TTFT windows compose exactly when even their releases/deadlines do not overlap.
    spans=[]
    group=[]
    end=-1
    for i,o in enumerate(offers):
        if group and o.release>=end:
            spans.append(group)
            group=[]
        group.append(i)
        end=max(end,o.first_due) if len(group)>1 else o.first_due
    spans.append(group)
    found={}
    for component in spans:
        blocks=[component] if len(component)<=15 else [component[j:j+10] for j in range(len(component)-9)]
        for ids in blocks:
            orders=[ids,sorted(ids,key=lambda i:offers[i].first_due)]
            for order in orders:
                for lo in range(len(order)):
                    for size in (3,4,6,8,len(order)):
                        if size>len(order)-lo:
                            continue
                        key=tuple(sorted(order[lo:lo+size]))
                        if key not in found:
                            found[key]=prefills([offers[j] for j in key],pref)
    return [(idx,k) for idx,k in found.items() if k < len(idx)]


def pin_separator(os,sizes,pref,refs,tapes,core,draft,mode):
    a,b=endpoints(os,sizes,pref)
    typ="critical" if mode=="given" else mode
    private={o.row:critical_prefix(o,sizes[o.row],core) if mode=="given" else
             private_prefix(o,sizes[o.row],refs.get(o.row),tapes.get(o.row),core,draft,mode) for o in os}
    for o in os:
        s=private[o.row]
        assert all(0<=y-x<=o.gap for x,y in zip(s,s[1:]))
    prompt,work=interval_work(os,pref,private,a,b)
    ratio=concurrency(core,draft,typ,3)
    # Keep only intervals that could separate some subset at this price.
    cut=(prompt.sum(axis=1)+work.sum(axis=1)>b-a)
    prompt,work,a,b=prompt[cut],work[cut],a[cut],b[cut]
    if not len(a):
        return lambda _: []
    budget=b-a
    seen=set()
    def generate(x):
        # The 1/2/3 most expensive weighted streams propose constraints. Rounding
        # down happens on the submitted integer coefficients, prior to the proof.
        pre=prompt@x
        weighted=work*x
        best=np.argsort(-weighted,axis=1,kind="stable")[:,:min(3,len(os))]
        earned=np.take_along_axis(weighted,best,axis=1).cumsum(axis=1)
        recent=[]
        for k in range(1,best.shape[1]+1):
            viol=(pre+earned[:,k-1]*PPM/ratio[k])/budget
            for i in np.argsort(-viol)[:12]:
                if viol[i]<=1+1e-7:
                    break
                subset=tuple(sorted(int(j) for j in best[i,:k] if work[i,j] and x[j]>0))
                key=int(i),subset
                if not subset or key in seen:
                    continue
                seen.add(key)
                coeff=prompt[i].copy()
                for j in subset:
                    coeff[j]+=work[i,j]*PPM//ratio[len(subset)]
                if coeff@x>budget[i]*(1+1e-7):
                    recent.append((coeff,int(budget[i]),["pin",typ,int(a[i]),int(b[i]),[os[j].row for j in subset]]))
        return recent
    return generate


def all_orders(os,pref):
    rows=[]
    for order in permutations(os):
        t=0
        items=[]
        for o in order:
            t=max(t,o.release)+pref[o.row]
            items.append([o.row,t,o.first_due])
            if t>o.first_due:
                break
        rows.append(dict(order=[o.row for o in order],through=items,
                         feasible=len(items)==len(os) and t<=order[-1].first_due))
    return rows


def main(output):
    refs,tapes,core,_,profiles,observed,sources=data()
    reports,small={},{}
    for q in (2,3):
        for s in (1,20):
            fs=full_window(q,s)
            for mask,os in (("all",fs),("known",[o for o in fs if o.row in tapes])):
                for price in ("dev","paid"):
                    pref=prices(os,observed,price)
                    sets=prefill_cuts(os,pref)
                    if q==3 and mask=="known":
                        small[f"x{s}/{price}"]=all_orders(os,pref)
                    for world in (("earliest","cap") if mask=="all" else ("cap",)):
                        sizes={o.row:outcome(o,refs,world) for o in os}
                        for mode in ("given","mix","split"):
                            A,b,names,_=make_constraints(os,sizes,pref,refs,tapes,core,profiles["fastest"],mode)
                            if sets:
                                extra=np.zeros((len(sets),len(os)),dtype=np.int64)
                                for i,(idx,num) in enumerate(sets):
                                    extra[i,list(idx)]=1
                                    names.append(["prefill_set",[os[j].row for j in idx],num])
                                A=np.vstack((A,extra))
                                b=np.concatenate((b,[k for _,k in sets]))
                            gen=pin_separator(os,sizes,pref,refs,tapes,core,profiles["fastest"],mode)
                            key=f"q{q}/x{s}/{mask}/{price}/{world}/{mode}"
                            reports[key]=pack(os,A,b,names,gen)
    with output.open("x") as f:
        json.dump(dict(panels=reports,first_token_permutations=small,sources=sources,
                       scope="Supplementary necessary cuts. Subset DP checks every order of an included prefill "
                             "set. A pinned stream's private decode time can overlap with other streams only "
                             "outside of all the mandatory exclusive prep in the interval."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
