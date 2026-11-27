"""Replay candidate retention and solve the minimum-block path over the full causal shortlist."""

import argparse
import json
from math import log
from pathlib import Path

import numpy as np

from logit_direction import digest,read
from successor_schedule import allocation


METHODS=("copy","bigram","recycle","prior","prior_two","raw","diag","rank","rank_prior")
BASE=("copy","bigram","recycle","prior")


def children(r,method):
    if method=="copy":
        return [] if r["copy"] is None else [r["copy"]]
    if method in ("bigram","recycle"):
        return r["bigram" if method=="bigram" else "recycled"][:1]
    if method in ("prior","prior_two"):
        return r["candidates"][:2 if method=="prior_two" else 1]
    axis={"raw":0,"diag":1,"rank":2,"rank_prior":2}[method]
    score=r["scores"][axis]
    if method=="rank_prior":
        score=[x+log(y) for x,y in zip(score,r["prior"],strict=True)]
    return [min(zip(score,r["candidates"],strict=True),key=lambda a:(-a[0],a[1]))[1]]


def lower_bound(pos):
    n=len(pos)
    dist=[0]*(n+1)
    advances=[]
    for i in reversed(range(n)):
        hit=i+1<n and pos[i]["chosen"] in pos[i]["candidates"]
        dist[i]=1+min(dist[i+1],dist[i+2]) if hit else 1+dist[i+1]
    j=0
    while j<n:
        jump=2 if j+1<n and pos[j]["chosen"] in pos[j]["candidates"] else 1
        advances.append(jump)
        j+=jump
    if len(advances)!=dist[0]:
        raise ValueError("independent maximal path matching differs")
    return dict(blocks=dist[0],groups=dist[0]+1,advances=advances)


def replay(pos,trace,method,allocation_name):
    i=0
    groups=blocks=misses=0
    ready=False
    events=[]
    while i<len(pos):
        s=children(pos[i],method)
        true=trace[i]["chosen"]
        advance=2 if (i+1<len(pos) and true in s) else 1
        old_ready=ready
        groups+=1 if ready else 2
        blocks+=1
        ready=False
        if i+advance<len(pos):
            probs=trace[i]["late"]
            ps=dict(zip(probs["ids"],probs["probabilities"],strict=True))
            if len(s)==2:
                failure,success=2,1
            elif s:
                # Any unlisted word has p <= 1/17. Both allocation rules give the same slots at p=0 as at p<=1/17.
                if s[0] not in ps and np.min(probs["probabilities"])>.125:
                    raise ValueError("shortlist bound violated")
                failure,success=allocation(allocation_name,4,ps.get(s[0],0.))
            else:
                failure,success=4,0
            if advance==1:
                candidate=[w for w in probs["ids"] if w not in s][:failure]
            else:
                candidate=trace[i+1]["early"]["ids"][:success]
            ready=trace[i+advance-1]["chosen"] in candidate
            misses+=int(not ready)
        events.append(dict(start=i,prepared=old_ready,advance=advance,retained=s))
        i+=advance
    if groups!=1+blocks+misses:
        raise ValueError("warm start and boundary misses do not account for groups")
    return dict(groups=groups,blocks=blocks,boundary_misses=misses,events=events)


def report(raw,trace,protocol,weights,old_groups):
    data,earlier=read(raw),read(trace)
    previous=json.loads(old_groups.read_text())
    if (data[-1].get("positions")!=288 or data[0]["trace_sha256"]!=digest(trace)
            or data[0]["protocol_sha256"]!=digest(protocol) or data[1]["weights_sha256"]!=digest(weights)
            or previous["raw_sha256"]!=digest(trace)):
        raise ValueError("trajectory or calibrated head changed")
    old={r["i"]:r for r in earlier if r["kind"]=="prompt"}
    per={}
    for d in (r for r in data if r["kind"]=="prompt"):
        i=d["i"]
        pos=[r for r in data if r["kind"]=="position" and r["i"]==i]
        obs=[r for r in earlier if r["kind"]=="position" and r["i"]==i]
        if len(pos)!=48 or d["ids"]!=old[i]["ids"]:
            raise ValueError("prompt changed")
        bank=dict(zip(d["ids"],d["prompt_top"],strict=True))
        for j,(r,o) in enumerate(zip(pos,obs,strict=True)):
            if j>=3:
                bank[pos[j-3]["word"]]=pos[j-3]["target_top"]
            bg=data[0]["bigrams"].get(str(r["word"]),data[0]["unigrams"])
            lists=([] if r["copy"] is None else [r["copy"]],bg,bank.get(r["word"],[]))
            options={word for rows in lists for word in rows}
            def source_score(w):
                a,b,c=(1./(1+rows.index(w)) if w in rows else 0. for rows in lists)
                return (a+b)+c
            scores={w:source_score(w) for w in options}
            order=sorted(scores,key=lambda w:(-scores[w],w))[:16]
            if (order!=r["candidates"] or any(scores[w]!=y for w,y in zip(order,r["prior"],strict=True))
                    or r["bigram"]!=bg or r["recycled"]!=lists[2] or r["target_top"][0]!=o["chosen"]
                    or (r["chosen"],r["word"],r["copy"])!=(o["chosen"],o["word"],o["copy"])):
                raise ValueError("offline replay accessed the wrong logits or future position")
        policies={m:{a:replay(pos,obs,m,a) for a in ("balanced","probability")} for m in METHODS}
        if policies["copy"]["balanced"]["groups"]!=previous["per_prompt"][str(i)]["policies"]["balanced"]["groups"]:
            raise ValueError("identical copy control did not reproduce E160")
        hits={m:sum(r["chosen"] in children(r,m) for r in pos) for m in METHODS}
        hits["any"]=sum(r["chosen"] in r["candidates"] for r in pos)
        per[str(i)]=dict(domain=d["domain"],positions=len(pos),hits=hits,oracle=lower_bound(pos),policies=policies,
                         max_fp64_score_error=max(r["audit_error"] or 0. for r in pos))
    aggregate={}
    for domain in ("wiki_test","pg19","arithmetic","all"):
        pool=[p for p in per.values() if p["domain"]==domain or domain=="all"]
        groups={m+"_"+a:sum(p["policies"][m][a]["groups"] for p in pool) for m in METHODS for a in ("balanced","probability")}
        source=[m+"_"+a for m in BASE for a in ("balanced","probability")]
        best=min(source,key=groups.get)
        two="prior_two_balanced"
        practical="rank_prior_balanced"
        oracle=sum(p["oracle"]["groups"] for p in pool)
        aggregate[domain]=dict(positions=sum(p["positions"] for p in pool),hits={n:sum(p["hits"][n] for p in pool) for n in (*METHODS,"any")},
            groups=groups,best_one_source=best,oracle_groups=oracle,primary_over_one=groups[best]/groups[practical],
            primary_over_two=groups[two]/groups[practical],oracle_over_one=groups[best]/oracle,oracle_over_two=groups[two]/oracle,
            maximum_group_time_for_1_15_vs_two=groups[two]/(1.15*groups[practical]))
    return dict(revision=data[0]["revision"],wiki_revision=data[0]["wiki_revision"],seconds=data[-1]["seconds"],
                raw_sha256=digest(raw),trace_sha256=digest(trace),weights_sha256=digest(weights),protocol_sha256=digest(protocol),
                previous_groups_sha256=digest(old_groups),per_prompt=per,domains=aggregate)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","trace","protocol","weights","old_groups"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
