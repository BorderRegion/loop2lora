"""Certify two-live service with ordered token ranges, native prefill precedence and terminal heads."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from elastic_arrival_envelope import digest
from elastic_arrival_schedule import costs,prefill_prices
from elastic_entry_sources import entry_span


NS=10**9


def window_bounds(o,end,pref,steps,core):
    n,R=len(steps),o.depth
    a,b=core[2]-core[1],2*core[1]-core[2]
    assert min(a,b)>=0
    due=[min(end,o.first_due+i*o.gap) for i in range(n+1)]
    latest=due[:]
    # When position v-1 ends, give the lane one additional already finished position.
    # Positions v+1 onwards still need all their work. In isolation a singleton pass
    # costs at least a+b and a paired pass at least 2a+b.
    for v in range(1,n+1):
        start=v+1
        prev=now=0
        for j in range(start,n):
            length=j-start+1
            if j>start:
                nxt=max(now+steps[j-1],prev+R if length>2 else 0)
                prev,now=now,nxt
            tail=a*R*length+b*(now+R)
            latest[v]=min(latest[v],due[j+1]-tail)
    earliest=[o.release+pref]
    prev=now=0
    for i in range(1,n):
        nxt=max(now+steps[i-1],prev+R if i>=2 else 0)
        prev,now=now,nxt
        work=(i-1)*R+steps[i-1]
        earliest.append(o.release+pref+a*work+b*now)
    return earliest,latest,due


def problem(cohort,end,events,source,pref,core,head,stride):
    parts=[]
    serial=[]
    for o in cohort:
        steps=[0 if source=="given" or e.get(source,False) else e["shallow"] for e in events[o.row]]
        n=len(steps)
        early,late,due=window_bounds(o,end,pref[o.row],steps,core)
        serial.append(dict(row=o.row,kind="prefill",start=o.release,end=o.first_due,time=pref[o.row]))
        parts.append(dict(row=o.row,whole=True,start=early[0],end=late[-1],work=n*o.depth,
                          span=entry_span(steps,o.depth),lo=0,hi=n))
        # All scheduled readout widths are charged separately from the bare Core. Using
        # the cheapest per-position read anywhere in the menu even allows arbitrary pooling.
        head_floor=min(head[w]//w for w in range(1,len(head)))
        for lo in range(0,n,stride):
            hi=min(n,lo+stride)
            parts.append(dict(row=o.row,whole=False,start=early[lo],end=late[hi],
                              work=(hi-lo)*o.depth,span=entry_span(steps[lo:hi],o.depth),lo=lo,hi=hi))
            serial.append(dict(row=o.row,kind="minimum_head_time",start=early[lo],end=due[hi],
                               time=(hi-lo)*head_floor))
    assert all(p["end"]>p["start"] for p in parts+serial)
    return dict(parts=parts,serial=serial)


def intervals(p):
    parts,serial=p["parts"],p["serial"]
    times=sorted({t for item in parts+serial for t in (item["start"],item["end"])})
    whole={x["row"]:i for i,x in enumerate(parts) if x["whole"]}
    result=[]
    for left,right in zip(times,times[1:]):
        eligible={}
        for i,x in enumerate(parts):
            if not x["whole"] and x["start"]<=left<right<=x["end"]:
                eligible.setdefault(whole[x["row"]],[]).append(i)
        scalars=[j for j,x in enumerate(serial) if x["start"]<=left<right<=x["end"]]
        result.append((right-left,eligible,scalars))
    return result


def options(eligible,work,span):
    # Each possible lane earns whole-lane and per-interval credits. With two cells they
    # can occupy the same token range or different ranges. No other work earns credit.
    result={}
    for whole,chunks in eligible.items():
        ranks=sorted(chunks,key=lambda i:work[i]+span[i],reverse=True)
        first=ranks[0]
        one=work[whole]+span[whole]+work[first]+span[first]
        ix=max(chunks,key=lambda i:2*work[i]+span[i])
        best=2*work[ix]+span[ix]
        chosen=(ix,ix)
        if len(ranks)>1:
            a,b=ranks[:2]
            alt=work[a]+span[a]+work[b]+span[b]
            if alt>best:
                best,chosen=alt,(a,b)
        two=2*work[whole]+span[whole]+best
        result[whole]=((0,()),(one,(first,)),(two,chosen))
    return result


def certificate_check(p,core,weights):
    work,span,serial=weights
    assert min(work+span+serial)>=0
    demand=0
    for x,a,b in zip(p["parts"],work,span,strict=True):
        if "recipes" in x:
            c=serial[x["head_fund"]] if "head_fund" in x else 0
            demand+=min(a*w+b*h+Fraction(c*q,NS) for w,h,q in x["recipes"])
        else:
            demand+=a*x["work"]+b*x["span"]
    demand+=sum(Fraction(x["time"]*c,NS) for x,c in zip(p["serial"],serial,strict=True))
    supply=Fraction(0)
    for duration,eligible,scalars in intervals(p):
        best=Fraction(max((serial[j] for j in scalars),default=0),NS)
        # Enumerate occupancies independently of the greedy width ranking used to fit
        # prices. Also enumerate the actual two range choices for each lane.
        choices=[]
        for whole,chunks in eligible.items():
            single=max(work[i]+span[i] for i in chunks)+work[whole]+span[whole]
            pair=max(work[i]+work[j]+span[i]+(span[j] if i!=j else 0)
                     for i,j in product(chunks,repeat=2))+2*work[whole]+span[whole]
            choices.append((0,single,pair))
        for widths in product(range(3),repeat=len(choices)):
            n=sum(widths)
            if n:
                best=max(best,Fraction(sum(v[w] for v,w in zip(choices,widths,strict=True)),core[n]))
        supply+=duration*best
    return demand,supply


def solve(p,core):
    parts,serial=p["parts"],p["serial"]
    ep=intervals(p)
    n,m,E=len(parts),len(serial),len(ep)
    choice_ids=[i for i,part in enumerate(parts) if "recipes" in part]
    y0=2*n+m
    z0=y0+len(choice_ids)
    cols,rows,vals,ub=[],[],[],[]
    patterns=set()
    def add(items,bound):
        for j,v in items:
            rows.append(len(ub));cols.append(j);vals.append(v)
        ub.append(bound)
    def pattern(e,active):
        key=(e,tuple(sorted((w,tuple(sorted(ch))) for w,ch in active.items())))
        if key in patterns:
            return False
        patterns.add(key)
        co=[]
        for whole,chunks in active.items():
            co.extend([(whole,len(chunks)),(whole+n,1)])
            co.extend((i,1) for i in chunks)
            co.extend((i+n,1) for i in set(chunks))
        width=sum(len(v) for v in active.values())
        add([*co,(z0+e,-core[width]/NS)],0)
        return True
    for e,(_,eligible,scalars) in enumerate(ep):
        for wh,chunks in eligible.items():
            for i in chunks:
                pattern(e,{wh:(i,)})
        for j in scalars:
            add([(2*n+j,1),(z0+e,-1)],0)
    total=sum(dt for dt,_,_ in ep)/NS
    add([(z0+e,dt/NS) for e,(dt,_,_) in enumerate(ep)],total)
    for j,i in enumerate(choice_ids):
        for w,h,q in parts[i]["recipes"]:
            items=[(y0+j,1),(i,-w),(n+i,-h)]
            if q:
                items.append((2*n+parts[i]["head_fund"],-q/NS))
            add(items,0)
    objective=-np.array([x["work"] if "recipes" not in x else 0 for x in parts]
                        +[x["span"] if "recipes" not in x else 0 for x in parts]
                        +[x["time"]/NS for x in serial]+[1]*len(choice_ids)+[0]*E)
    for it in range(60):
        mat=coo_matrix((vals,(rows,cols)),shape=(len(ub),z0+E)).tocsr()
        res=linprog(objective,A_ub=mat,b_ub=ub,bounds=(0,None),method="highs")
        if not res.success:
            raise ValueError(res.message)
        x=res.x
        before=len(patterns)
        for e,(_,eligible,_) in enumerate(ep):
            opt=options(eligible,x[:n],x[n:2*n])
            increments=[]
            for wh,v in opt.items():
                increments.extend([(v[1][0],1,wh),(v[2][0]-v[1][0],2,wh)])
            increments.sort(key=lambda z:(-z[0],z[1],z[2]))
            active={}
            value=0.
            for width,(val,level,wh) in enumerate(increments,1):
                active[wh]=opt[wh][level][1]
                value+=val
                if value>x[z0+e]*core[width]/NS+1e-9:
                    pattern(e,active)
        # A positive bound must pass the independent integer check, even when a
        # resource pattern was absent from the fitted optimization.
        if -res.fun>total+1e-8:
            weights=[[max(0,round(float(v)*10**12)) for v in arr]
                     for arr in (x[:n],x[n:2*n],x[2*n:y0])]
            a,b=certificate_check(p,core,weights)
            if a>b:
                return dict(weights=weights,demand=str(a),supply=str(b),iterations=it+1)
        if len(patterns)==before:
            break
    return None


def main(args):
    data=json.loads(args.bounds.read_bytes())
    ev={int(k):v for k,v in data["events"].items()}
    offers,end,est,core,head=costs()
    controls=[("dev","given",[14119,14123,14124,14127,14130]),
              ("dev","shallow_only",[14119,14122,14123,14124])]
    cases=[]
    for label,src,g in controls:
        cases.append((label,src,g,True))
    for label in ("dev","paid_guest"):
        for src in ("union1","union8","union32","unlimited_dictionary","given"):
            base="unlimited_dictionary" if src=="given" else src
            for g in data["panels"][label][base]["groups"]:
                if (not g["certificate"] or src=="given") and (label,src,g["rows"],True) not in cases:
                    cases.append((label,src,g["rows"],False))
    if args.refine:
        a=[14119,14122,14124,14130]
        b=[14119,14123,14124,14127,14130]
        for row in ev.values():
            for x in row:
                x["copy_table_oracle"]=x["edge"] or x["dict_pick"]
        cases=[("dev","unlimited_dictionary",b,False),("paid_guest","shallow_only",a,False),
               ("paid_guest","copy_table_oracle",a,False),("paid_guest","union1",a,False),
               ("dev","given",b,True),("dev","shallow_only",[14119,14122,14123,14124],True)]
    with args.output.open("x",buffering=1) as stream:
        for label,src,group,control in cases:
            cohort=[o for o in offers if o.row in group]
            pref=prefill_prices(label,est)
            for stride in args.strides:
                p=problem(cohort,end,ev,src,pref,core,head,stride)
                proof=solve(p,core)
                # A known feasible price schedule must survive every relaxation.
                if control and proof:
                    raise ValueError(f"separated a constructive control: {label} {src} {group}")
                if proof or stride==args.strides[-1]:
                    line=dict(label=label,source=src,group=group,control=control,stride=stride,
                              certificate=proof,problem=p if proof else None,base_sha256=digest(args.bounds))
                    stream.write(json.dumps(line,separators=(",",":"))+"\n")
                    print(label,src,group,stride,bool(proof),flush=True)
                    break


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bounds",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--strides",nargs="+",type=int,default=[64,24])
    p.add_argument("--refine",action="store_true")
    main(p.parse_args())
