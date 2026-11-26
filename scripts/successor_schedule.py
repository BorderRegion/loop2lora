"""Replay verification-block boundary predictions and the exact number of four-sweep recovery groups."""

import argparse
from collections import defaultdict
import json
from math import floor
from pathlib import Path

from logit_direction import digest,read


def continuation(prefix):
    best=(0,-1)
    for stop in range(1,len(prefix)):
        length=0
        while length<min(6,stop) and prefix[stop-length-1]==prefix[-length-1]:
            length+=1
        if length:
            best=max(best,(length,stop))
    return None if best[1]<0 else prefix[best[1]]


def blocks(positions,maximum):
    out=[]
    i=0
    while i<len(positions):
        count=1
        while (count<maximum and i+count<len(positions)
               and positions[i+count-1]["copy"]==positions[i+count-1]["chosen"]):
            count+=1
        out.append((i,count))
        i+=count
    return out


def allocation(method,k,p):
    if p is None or method=="first":
        return k,0
    if method=="last":
        return 0,k
    if method=="likely":
        return (0,k) if p>=.5 else (k,0)
    if method=="balanced":
        return k-k//2,k//2
    if method=="probability":
        success=max(1,min(k-1,int(floor(k*p+.5))))
        return k-success,success
    raise ValueError("unknown destination policy")


def replay(pos,bs,method,k):
    prepared=False
    hits=misses=0
    sequence=[]
    issued=0
    for index,(start,count) in enumerate(bs):
        if start!=issued:
            raise ValueError("verification skipped a committed position")
        needed=1 if prepared else 2
        record=dict(start=start,count=count,groups=needed)
        issued+=count
        prepared=False
        if index+1<len(bs):
            r=pos[start]
            word=pos[issued-1]["chosen"]
            if method=="oracle":
                prepared=True
            elif method=="single":
                prepared=word in r["late"]["ids"][:k]
            else:
                left,right=allocation(method,k,r["late"]["copy_probability"])
                if count==1:
                    candidates=[w for w in r["late"]["ids"] if w!=r["copy"]][:left]
                elif count==2:
                    candidates=pos[start+1]["early"]["ids"][:right]
                else:
                    raise ValueError("only paired blocks have two destinations")
                prepared=word in candidates
                record.update(failure_slots=left,success_slots=right)
            record["next_ready"]=prepared
            if prepared:
                hits+=1
            else:
                misses+=1
        sequence.append(record)
    groups=sum(r["groups"] for r in sequence)
    if groups!=len(bs)+1+misses or issued!=len(pos) or hits+misses!=len(bs)-1:
        raise ValueError("group identity or causal emission count failed")
    return dict(groups=groups,blocks=len(bs),ready=hits,misses=misses,events=sequence)


def report(raw,protocol,reference):
    data=read(raw)
    if (data[0]["protocol_sha256"]!=digest(protocol) or data[0]["reference_sha256"]!=digest(reference)
            or data[-1].get("positions",0)<=0):
        raise ValueError("incomplete trace")
    docs=[r for r in data if r["kind"]=="prompt"]
    if len(docs)!=6:
        raise ValueError("incomplete panel")
    per={}
    domains=defaultdict(list)
    for d in docs:
        i=d["i"]
        pos=[r for r in data if r["kind"]=="position" and r["i"]==i]
        prefix=list(d["ids"])
        if [r["chosen"] for r in pos]!=d["outputs"] or not pos or pos[0]["word"]!=d["first"]:
            raise ValueError("wrong generated chain")
        for t,r in enumerate(pos):
            prefix.append(r["word"])
            if (r["j"]!=t or r["copy"]!=continuation(prefix)
                    or (t and r["word"]!=pos[t-1]["chosen"]) or (r["chosen"]==data[0]["eos"] and t+1<len(pos))):
                raise ValueError("future token entered the proposer")
            for how in ("early","late"):
                row=r[how]
                if len(set(row["ids"]))!=16 or any(a<b for a,b in zip(row["probabilities"],row["probabilities"][1:])):
                    raise ValueError("candidate shortlist is not in descending score order")
        costs={}
        for width in (1,2,4,8):
            bs=blocks(pos,width)
            costs["ordinary_"+str(width)]={"groups":2*len(bs),"blocks":len(bs)}
        one,two=blocks(pos,1),blocks(pos,2)
        for k in (1,2,4,8):
            costs["single_"+str(k)]=replay(pos,one,"single",k)
        for method in ("first","last","likely","balanced","probability","oracle"):
            costs[method]=replay(pos,two,method,4)
        stats=dict(positions=len(pos),valid_copy=sum(r["copy"] is not None for r in pos),
                   correct_copy=sum(r["copy"]==r["chosen"] for r in pos),
                   late_cover={str(k):sum(r["chosen"] in r["late"]["ids"][:k] for r in pos) for k in (1,2,4,8)},
                   early_cover={str(k):sum(r["chosen"] in r["early"]["ids"][:k] for r in pos) for k in (1,2,4,8)})
        per[str(i)]=dict(domain=d["domain"],stats=stats,policies=costs)
        domains[d["domain"]].append(str(i))
    domains["all"]=list(per)
    aggregate={}
    for name,indices in domains.items():
        groups={k:sum(per[i]["policies"][k]["groups"] for i in indices) for k in per[indices[0]]["policies"]}
        comparator=[n for n in groups if n.startswith(("ordinary_","single_")) or n in ("first","last","likely")]
        best=min(comparator,key=groups.get)
        available=min((n for n in groups if n!="oracle"),key=groups.get)
        same_budget=min(("first","last","likely","balanced","probability"),key=groups.get)
        aggregate[name]=dict(positions=sum(per[i]["stats"]["positions"] for i in indices),groups=groups,
              best_comparator=best,compared_ratio=groups[best]/groups["probability"],best_available=available,
              best_same_budget=same_budget,oracle_over_best_same_budget=groups[same_budget]/groups["oracle"],
              oracle_over_best_available=groups[available]/groups["oracle"])
    return dict(revision=data[0]["revision"],wiki_revision=data[0]["wiki_revision"],seconds=data[-1]["seconds"],
                raw_sha256=digest(raw),protocol_sha256=digest(protocol),reference_sha256=digest(reference),
                per_prompt=per,domains=aggregate)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","protocol","reference"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
