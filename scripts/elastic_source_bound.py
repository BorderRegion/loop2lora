"""Exact dual certificates for any interleaving of a menu of causal per-request programs."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from elastic_flood_envelope import epochs
from elastic_source_program import MODES, PACKET, as_visits, data
from elastic_source_service import factory


NS = 10**9
DRAFT = 14
HEAD_UNIT = 15
LIMIT = 64


def obligations(offers,end,pref,refs,plans,core,head,profiles,band,choices_by_row=None):
    unit=min(Fraction(core[w],w) for w in range(1,PACKET+1))
    allowed,alone={},{}
    for o in offers:
        row=o.row
        count=len(refs[row]["words"])-1
        last=min(end,o.first_due+count*o.gap)
        start=o.release+pref[row]
        floor=count*o.depth*unit
        if not refs[row]["complete"] or start>o.first_due:
            assert start>o.first_due or start+floor>last
            alone[row]=dict(start=start,end=last,reason="prefill_or_free_true_inputs",target_floor_ns=str(floor))
            continue
        choices={}
        trials={}
        fastest_tag=2
        for mode in MODES if choices_by_row is None else choices_by_row[row]:
            trace=plans(row,mode)
            steps=as_visits(o,trace,pref[row],end,core,head,profiles,band)
            trials[mode]=dict(latest_start=steps[1][0],private_solo_ns=steps[2][0]-pref[row])
            if steps[1][0]<o.release:
                continue
            demand=Counter(DRAFT if op.kind=="draft" else op.width for op in trace)
            demand[HEAD_UNIT]=sum(op.heads for op in trace)
            hist=[op.history for op in trace if op.kind=="draft"]
            if hist:
                fastest_tag=min(fastest_tag,*(0 if band=="flat" or h<=128 or (band=="measured" and h>2048)
                                               else 1 if h<=512 else 2 for h in hist))
            choices[mode]=dict(demand)
        alone[row]=dict(start=start,end=last,release=o.release,programs=trials)
        if choices:
            allowed[row]=dict(row=row,release=o.release,first_due=o.first_due,begin=start,end=last,
                              prefill=pref[row],programs=choices,min_tier=fastest_tag)
    return allowed,alone


def role_time(d,w,mode):
    if isinstance(mode,int):
        return d+w-(min(d,w)*mode+999_999)//1_000_000
    return max(d,w)


class Capacity:
    """A dispatch picks one available opcode per lane under a single 64-position limit."""
    def __init__(self,rows,core,profiles,mode):
        self.rows=rows
        self.mode=mode
        self.ks=[sorted({k for p in r["programs"].values() for k in p if k!=HEAD_UNIT}) for r in rows]
        self.indices=[]
        self.costs=[]
        for tier,label in enumerate(("fastest","512","2048")):
            cost=np.ones((5,LIMIT+1),dtype=np.int64)
            cells=[]
            for d in range(5):
                for w in range(LIMIT-PACKET*d+1):
                    if not d and not w or (d and w and mode=="split"):
                        continue
                    fee=max(profiles["fastest"][d],profiles[label][1] if d else 0)
                    cost[d,w]=role_time(fee,core[w],mode)
                    cells.append((d,w))
            self.indices.append(tuple(map(np.asarray,zip(*cells))))
            self.costs.append(cost)

    def best(self,active,weights,exact=False):
        if not active:
            return 0,1,[0]*len(self.rows)
        best_credit,best_ns,best_path=0,1,0
        dtype=np.int64 if exact else np.float64
        # Each category uses an optimistic group price for its most expensive single
        # draft. All cheaper categories are separately evaluated at their own price.
        for tier in sorted({0,*(self.rows[i]["min_tier"] for i in active if DRAFT in self.ks[i])}):
            gain=np.full((5,LIMIT+1),-1,dtype=dtype)
            gain[0,0]=0
            path=np.zeros((5,LIMIT+1),dtype=np.int64)
            for i in active:
                nxt=gain.copy()
                paths=path.copy()
                for k in self.ks[i]:
                    if k==DRAFT and self.rows[i]["min_tier"]>tier:
                        continue
                    d,w=(1,0) if k==DRAFT else (0,k)
                    before=gain[:5-d,:LIMIT+1-w]
                    after=nxt[d:,w:]
                    delta=before+weights[i][k]
                    better=(before>=0)&(delta>after)
                    after[better]=delta[better]
                    paths[d:,w:][better]=path[:5-d,:LIMIT+1-w][better]+(k<<(4*i))
                gain,path=nxt,paths
            ix=self.indices[tier]
            units=gain[ix]
            prices=self.costs[tier][ix]
            if exact:
                for n in np.flatnonzero(units>0):
                    credit,ns=int(units[n]),int(prices[n])
                    if credit*best_ns>best_credit*ns:
                        best_credit,best_ns,best_path=credit,ns,int(path[ix[0][n],ix[1][n]])
            else:
                n=int(np.argmax(units/prices))
                credit,ns=units[n],int(prices[n])
                if credit*best_ns>best_credit*ns:
                    best_credit,best_ns,best_path=credit,ns,int(path[ix[0][n],ix[1][n]])
        return best_credit,best_ns,[(best_path>>(4*i))&15 for i in range(len(self.rows))]

    def price(self,choice,core,profiles):
        drafts=[i for i,k in enumerate(choice) if k==DRAFT]
        category=max((self.rows[i]["min_tier"] for i in drafts),default=0)
        d=profiles["fastest"][len(drafts)]
        if drafts:
            d=max(d,profiles[("fastest","512","2048")[category]][1])
        w=sum(k for k in choice if k!=DRAFT)
        return role_time(d,core[w],self.mode)


def verify(rows,ep,cap,weights,head_floor):
    assert all(int(x)==x>=0 for vec in weights for x in vec)
    assert sum(max(w) for w in weights)<2**61
    demand=Fraction(0)
    for r,w in zip(rows,weights,strict=True):
        demand+=Fraction(w[HEAD_UNIT]*r["prefill"],NS)
        demand+=min(sum(n*w[k] for k,n in p.items() if k!=HEAD_UNIT)
                    +Fraction(w[HEAD_UNIT]*head_floor*p[HEAD_UNIT],NS) for p in r["programs"].values())
    supply=Fraction(0)
    rates={}
    for duration,active,available in ep:
        if active not in rates:
            u,t,_=cap.best(active,weights,True)
            rates[active]=Fraction(u,t)
        rate=max(rates[active],Fraction(max((weights[i][HEAD_UNIT] for i in available),default=0),NS))
        supply+=duration*rate
    return demand,supply


def separate(rows,core,head_floor,profiles,mode):
    ep=epochs(rows)
    cap=Capacity(rows,core,profiles,mode)
    n=len(rows)
    start=n*(HEAD_UNIT+1)
    slope=start+n
    dim=slope+len(ep)
    matrix,rhs=[],[]
    def add(coeff,b):
        a=np.zeros(dim)
        for i,v in coeff:
            a[i]+=v
        matrix.append(a)
        rhs.append(b)
    seen=set()
    def pattern(e,choice):
        key=e,tuple(choice)
        if key in seen:
            return
        seen.add(key)
        add([(i*(HEAD_UNIT+1)+k,1) for i,k in enumerate(choice) if k]+
            [(slope+e,-cap.price(choice,core,profiles)/NS)],0)
    for i,r in enumerate(rows):
        base=i*(HEAD_UNIT+1)
        for p in r["programs"].values():
            add([(start+i,1)]+[(base+k,-v if k!=HEAD_UNIT else -v*head_floor/NS) for k,v in p.items()],0)
    for e,(_,active,available) in enumerate(ep):
        for i in available:
            add([(i*(HEAD_UNIT+1)+HEAD_UNIT,1),(slope+e,-1)],0)
        for i in active:
            choice=[0]*n
            for k in cap.ks[i]:
                choice[i]=k
                pattern(e,choice)
    total=sum(t for t,_,_ in ep)/NS
    add([(slope+e,t/NS) for e,(t,_,_) in enumerate(ep)],total)
    obj=np.zeros(dim)
    obj[start:slope]=-1
    for i,r in enumerate(rows):
        obj[i*(HEAD_UNIT+1)+HEAD_UNIT]=-r["prefill"]/NS
    for _ in range(96):
        solution=linprog(obj,A_ub=np.array(matrix),b_ub=rhs,bounds=(0,None),method="highs-ds")
        if not solution.success:
            raise RuntimeError(solution.message)
        if -solution.fun<=total+1e-8:
            return None
        values=solution.x[:start].reshape(n,HEAD_UNIT+1)
        patterns={}
        before=len(seen)
        for e,(_,active,_) in enumerate(ep):
            if active not in patterns:
                patterns[active]=cap.best(active,values)
            reward,t,choice=patterns[active]
            if reward*NS>(solution.x[slope+e]+1e-9)*t:
                pattern(e,choice)
        if len(seen)==before:
            weights=np.maximum(0,np.rint(values*10**9)).astype(np.int64).tolist()
            demand,supply=verify(rows,ep,cap,weights,head_floor)
            if demand>supply:
                return dict(weights=weights,demand=str(demand),supply=str(supply))
            return None
    return None


def count(offers,allowed,core,head,profiles,mode):
    order=[o.row for o in offers if o.row in allowed]
    assert order[0]==offers[0].row
    floor=min(h//w for w,h in enumerate(head) if w)
    exclusions=[]
    groups=[[order[0]]]
    for size in range(2,len(order)+1):
        survive=[]
        for tail in combinations(order[1:],size-1):
            ids=[order[0],*tail]
            if any(set(x["rows"]).issubset(ids) for x in exclusions):
                continue
            cert=separate([allowed[r] for r in ids],core,floor,profiles,mode)
            if cert:
                exclusions.append(dict(rows=ids,**cert))
            else:
                survive.append(ids)
        if not survive:
            break
        groups=survive
    return dict(upper=len(groups[0]),largest_unexcluded=groups,exclusions=exclusions,head_floor=floor)


def main(output):
    refs,tapes,shallow,panels,core,head,profiles,_=data()
    reports={}
    for label,pop,end,_,pref in panels[:2]:
        for band in ("flat","measured","2048_tail"):
            plans=factory(pop,refs,tapes,shallow,core,head,profiles,band)
            allowed,alone=obligations(pop,end,pref,refs,plans,core,head,profiles,band)
            arm={m:count(pop,allowed,core,head,profiles,m) for m in ("split","mix")}
            reports[label+"/"+band]=dict(allowed=allowed,isolated=alone,**arm)
    with output.open("x") as f:
        json.dump(dict(panels=reports,scope="Ex-post admission, ex-post choice of any registered local "
                       "program per lane and any feasible dispatch order. Includes unrestricted "
                       "perfect 13-wide inputs for independently excluding the unfinished lanes. "
                       "Applies only to this offered request window and named program family."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
