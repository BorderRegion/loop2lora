"""Price each actual local opcode only in time intervals where its input and delivery allow it."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from elastic_arrival_envelope import digest
from elastic_source_bound import Capacity, DRAFT, HEAD_UNIT, NS, obligations
from elastic_source_program import as_visits, data
from elastic_source_service import factory


def time_windows(rows,ref_by,plans,pref,end,core,head,profiles,band,subdivide):
    cuts={t for r in rows for t in (r["release"],r["begin"],r["first_due"],r["end"],
                                    r["first_due"]-r["prefill"])}
    cuts=sorted(cuts)
    if subdivide>1:
        cuts=sorted(set(cuts)|{a+(b-a)*j//subdivide for a,b in zip(cuts,cuts[1:]) for j in range(1,subdivide)})
    floor=min(h//w for w,h in enumerate(head) if w)
    report=[]
    for r in rows:
        rid=r["row"]
        offer=ref_by[rid]
        choices={}
        for m in r["programs"]:
            tr=plans(rid,m)
            events,latest,_,_,_=as_visits(offer,tr,pref[rid],end,core,head,profiles,band)
            by_scope=defaultdict(int)
            def need(k,start,finish,units):
                lo=bisect_right(cuts,start)-1
                hi=bisect_left(cuts,finish)-1
                assert 0<=lo<=hi<len(cuts)-1
                by_scope[k,lo,hi]+=units
            earliest=offer.release
            for j,a in enumerate(events):
                lf=latest[j]+a.ns
                if a.kind=="prefill":
                    need(HEAD_UNIT,earliest,lf,a.ns)
                else:
                    h=head[a.head]
                    need(DRAFT if a.kind=="draft" else a.width,earliest,lf-h,1)
                    if h:
                        need(HEAD_UNIT,earliest+a.ns-h,lf,a.head*floor)
                earliest+=a.ns
            choices[m]=dict(by_scope)
        report.append(choices)
    return cuts,report


def assess(rows,cuts,bags,cap,weights):
    x=weights
    assert all(0<=a<2**55 for ew in x for w in ew for a in w)
    demand=Fraction(0)
    for i,choices in enumerate(bags):
        def value(bag):
            total=Fraction(0)
            for (k,lo,hi),units in bag.items():
                reward=min(x[e][i][k] for e in range(lo,hi+1))
                total+=Fraction(reward*units,NS if k==HEAD_UNIT else 1)
            return total
        demand+=min(value(bag) for bag in choices.values())
    supply=Fraction(0)
    for e,(a,b) in enumerate(zip(cuts,cuts[1:])):
        active=tuple(i for i,r in enumerate(rows) if r["begin"]<=a<b<=r["end"])
        available=[i for i,r in enumerate(rows) if r["begin"]<=a<b<=r["end"] or r["release"]<=a<b<=r["first_due"]]
        credit,cost,_=cap.best(active,x[e],True)
        supply+=(b-a)*max(Fraction(credit,cost),Fraction(max((x[e][i][HEAD_UNIT] for i in available),default=0),NS))
    return demand,supply


def separate(rows,cuts,bags,core,profiles,mode):
    n=len(rows)
    epochs=len(cuts)-1
    cap=Capacity(rows,core,profiles,mode)
    col={}
    def var(key):
        if key not in col:
            col[key]=len(col)
        return col[key]
    def weight(e,i,k):
        return var(("w",e,i,k))
    def rate(e):
        return var(("rate",e))
    constraints=[]
    def add(a,b=0):
        constraints.append((a,b))
    scope_vars={}
    for i,choices in enumerate(bags):
        for bag in choices.values():
            row=[(var(("minimum",i)),1)]
            for (k,l,h),units in bag.items():
                scope=(i,k,l,h)
                if scope not in scope_vars:
                    v=var(scope)
                    scope_vars[scope]=v
                    for e in range(l,h+1):
                        add([(v,1),(weight(e,i,k),-1)])
                row.append((scope_vars[scope],-units/(NS if k==HEAD_UNIT else 1)))
            add(row)
    seen=set()
    def pattern(e,choice):
        key=e,tuple(choice)
        if key not in seen:
            seen.add(key)
            add([(weight(e,i,k),1) for i,k in enumerate(choice) if k]+
                [(rate(e),-cap.price(choice,core,profiles)/NS)])
    active=[]
    for e,(a,b) in enumerate(zip(cuts,cuts[1:])):
        which=tuple(i for i,r in enumerate(rows) if r["begin"]<=a<b<=r["end"])
        active.append(which)
        for i,r in enumerate(rows):
            if i in which or r["release"]<=a<b<=r["first_due"]:
                add([(weight(e,i,HEAD_UNIT),1),(rate(e),-1)])
        for i in which:
            choice=[0]*n
            for k in cap.ks[i]:
                choice[i]=k
                pattern(e,choice)
    total=(cuts[-1]-cuts[0])/NS
    add([(rate(e),(b-a)/NS) for e,(a,b) in enumerate(zip(cuts,cuts[1:]))],total)
    obj=np.zeros(len(col))
    for i in range(n):
        obj[col["minimum",i]]=-1
    ids=np.full((epochs,n,HEAD_UNIT+1),-1,dtype=np.int32)
    for k,idx in col.items():
        if k[0]=="w":
            ids[k[1],k[2],k[3]]=idx
    for iteration in range(100):
        ri,ci,values=[],[],[]
        rhs=[]
        for j,(terms,b) in enumerate(constraints):
            rhs.append(b)
            for v,a in terms:
                ri.append(j)
                ci.append(v)
                values.append(a)
        arr=coo_matrix((values,(ri,ci)),shape=(len(rhs),len(col))).tocsr()
        res=linprog(obj,A_ub=arr,b_ub=rhs,bounds=(0,None),method="highs-ds")
        if not res.success:
            raise RuntimeError(res.message)
        if -res.fun<=total+1e-8:
            return None
        wages=res.x[ids].copy()
        wages[ids<0]=0
        before=len(seen)
        for e,which in enumerate(active):
            rev,t,c=cap.best(which,wages[e])
            if rev*NS>(res.x[col["rate",e]]+1e-8)*t:
                pattern(e,c)
        if before==len(seen):
            wages=np.maximum(0,np.rint(wages*10**9)).astype(np.int64).tolist()
            demand,supply=assess(rows,cuts,bags,cap,wages)
            if demand>supply:
                return dict(weights=wages,demand=str(demand),supply=str(supply),iterations=iteration+1)
            return None
    return None


def analyze(offers,end,pref,refs,tapes,shallow,core,head,profiles,band,group,subdivide=1):
    plans=factory(offers,refs,tapes,shallow,core,head,profiles,band)
    allowed,_=obligations(offers,end,pref,refs,plans,core,head,profiles,band)
    rows=[allowed[r] for r in group]
    cuts,bags=time_windows(rows,{o.row:o for o in offers},plans,pref,end,core,head,profiles,band,subdivide)
    return rows,cuts,bags


def main(output,bound):
    refs,tapes,shallow,panels,core,head,profiles,_=data()
    parent=json.loads(bound.read_bytes())["panels"]
    result={}
    label,offers,end,_,pref=panels[0]
    for band in ("flat","measured","2048_tail"):
        key=label+"/"+band
        cases=[]
        for g in parent[key]["mix"]["largest_unexcluded"]:
            assert len(g)==4
            for subdivisions in (1,2):
                rows,cuts,bags=analyze(offers,end,pref,refs,tapes,shallow,core,head,profiles,band,g,subdivisions)
                cert=separate(rows,cuts,bags,core,profiles,"mix")
                cases.append(dict(rows=g,subdivisions=subdivisions,cuts=cuts,certificate=cert))
                if cert:
                    break
        result[key]=cases
    with output.open("x") as f:
        json.dump(dict(bound=digest(bound),panels=result,
                       scope="Time-located necessary work. A certificate prices only fractions in intervals "
                       "eligible for that causal local action, giving the scheduler arbitrary fractional mixing."),f,
                  separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("bound",type=Path)
    args=p.parse_args()
    main(args.output,args.bound)
