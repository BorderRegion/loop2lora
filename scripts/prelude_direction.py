"""Compute exactly reachable shortlisted children and minimum real preparation groups."""

import argparse
from fractions import Fraction as Q
import json
from math import log
from pathlib import Path
from time import perf_counter

from logit_direction import digest,read
from successor_schedule import allocation


def reach(row,positive):
    ids=row["candidates"]
    bias=list(map(lambda v:Q(log(v)),row["prior"]))
    score=list(map(Q,row["scores"][2]))
    found=[]
    for i,w in enumerate(ids):
        lo=Q(0) if positive else None
        hi=None
        lop=hip=False
        for j,v in enumerate(ids):
            if i==j:
                continue
            delta=score[i]-score[j]
            rhs=bias[j]-bias[i]
            strict=v<w
            if not delta:
                if rhs>0 or (rhs==0 and strict):
                    break
                continue
            bound=rhs/delta
            if delta>0:
                if lo is None or bound>lo:
                    lo,lop=bound,strict
                elif bound==lo:
                    lop|=strict
            else:
                if hi is None or bound<hi:
                    hi,hip=bound,strict
                elif bound==hi:
                    hip|=strict
        else:
            if lo is not None and hi is not None and (lo>hi or (lo==hi and (lop or hip))):
                continue
            if lo is None and hi is None:
                a=Q(0)
            elif hi is None:
                a=lo+1
            elif lo is None:
                a=hi-1
            else:
                a=(lo+hi)/2
            win=min(range(len(ids)),key=lambda k:(-bias[k]-a*score[k],ids[k]))
            if ids[win]!=w:
                raise ValueError("exact rational endpoint is not reachable")
            found.append(w)
    if not found:
        raise ValueError("empty set of legal scores")
    return sorted(found)


def transition(i,N,word,rows,trace,mode):
    actual=rows[i]["chosen"]
    advance=2 if word==actual and i+1<N else 1
    stop=i+advance
    if stop==N:
        return stop,1
    r=trace[i]["late"]
    prob=dict(zip(r["ids"],r["probabilities"],strict=True)).get(word,0.)
    left,right=allocation(mode,4,prob)
    available=([x for x in r["ids"] if x!=word][:left] if advance==1 else trace[i+1]["early"]["ids"][:right])
    return stop,1+int(rows[stop-1]["chosen"] not in available)


def best_plan(allowed,rows,trace,modes,N=None):
    n=len(rows) if N is None else N
    dist=[0]*(n+1)
    decision=[None]*n
    for i in reversed(range(n)):
        options=[]
        for w in allowed[i]:
            for mode in modes:
                j,cost=transition(i,n,w,rows,trace,mode)
                options.append((cost+dist[j],j,w,mode,cost))
        dist[i],j,w,m,cost=min(options)
        decision[i]=(j,w,m,cost)
    p=0
    counts=1
    example=[]
    while p<n:
        j,w,m,c=decision[p]
        example.append([p,j,w,m,c])
        p=j
        counts+=c
    if counts!=1+dist[0]:
        raise ValueError("wrong optimal path cost")
    return dict(groups=counts,actions=example)


def exhaustive(i,n,allowed,rows,trace,modes):
    if i==n:
        return 0
    possible=[]
    for w in allowed[i]:
        for m in modes:
            j,cost=transition(i,n,w,rows,trace,m)
            possible.append(cost+exhaustive(j,n,allowed,rows,trace,modes))
    return min(possible)


def run(args):
    start=perf_counter()
    raw,trace=read(args.raw),read(args.trace)
    baseline=json.loads(args.summary.read_text())
    if (baseline["raw_sha256"]!=digest(args.raw) or baseline["trace_sha256"]!=digest(args.trace)
            or raw[-1].get("positions")!=288):
        raise ValueError("wrong model or menu")
    logs={}
    for p in (r for r in raw if r["kind"]=="prompt"):
        doc=p["i"]
        rows=[r for r in raw if r["kind"]=="position" and r["i"]==doc]
        ref=[r for r in trace if r["kind"]=="position" and r["i"]==doc]
        options={"positive":[reach(r,True) for r in rows],"signed":[reach(r,False) for r in rows],
                 "any":[r["candidates"] for r in rows]}
        result={}
        for tag,allowed in options.items():
            pool={}
            for m,mode in (("balanced",("balanced",)),("probability",("probability",)),("either",("balanced","probability"))):
                pool[m]=best_plan(allowed,rows,ref,mode)
            n=3
            check=1+exhaustive(0,n,allowed,rows,ref,("balanced","probability"))
            if check!=best_plan(allowed,rows,ref,("balanced","probability"),n)["groups"]:
                raise ValueError("full enumeration and dynamic program differ")
            result[tag]=dict(plans=pool,reachable=allowed if tag!="any" else None,
                             possible_hits=sum(r["chosen"] in a for r,a in zip(rows,allowed,strict=True)),short_check=check)
        logs[str(doc)]=dict(domain=p["domain"],results=result)
    domains={}
    for domain,ledger in baseline["domains"].items():
        pool=[v for v in logs.values() if domain=="all" or domain==v["domain"]]
        groups={tag:{m:sum(d["results"][tag]["plans"][m]["groups"] for d in pool)
                     for m in ("balanced","probability","either")} for tag in ("positive","signed","any")}
        control=min(ledger["groups"][ledger["best_one_source"]],ledger["groups"]["prior_two_balanced"])
        domains[domain]=dict(groups=groups,control=control,oracle_ratios={tag:control/a["either"] for tag,a in groups.items()},
            possible_hits={tag:sum(d["results"][tag]["possible_hits"] for d in pool) for tag in groups})
    return dict(revision=raw[0]["revision"],summary_sha256=digest(args.summary),protocol_sha256=digest(args.protocol),
                per_prompt=logs,domains=domains,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","trace","summary","protocol"):
        p.add_argument(name,type=Path)
    print(json.dumps(run(p.parse_args()),separators=(",",":"),allow_nan=False))
