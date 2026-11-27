"""Choose an ordinary whole-request admission rule using only native development prices and arrivals."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path


def cost(row,family,table):
    length=row["models"][family]["tokens"]
    edge=next(e for e in (512,1024,2048,4096) if length<=e)
    depth=row[family+"_depth"]
    native=table.get((depth,edge,"relaxed"))
    if native is None or native["itl_ns"] is None:
        return None
    prefill=native["ttft_ns"]//2
    return prefill,prefill+(row["output_budget"]-1)*(native["itl_ns"]//2),table[depth,edge,row["slo"]]


def priority(rule,due,work,rid):
    return (work,due,rid) if rule=="shortest" else (due,rid)


def simulate(rows,scale,table,family,cutoff,order):
    offers=[]
    for r in rows:
        prediction=cost(r,family,table)
        if prediction is None:
            continue
        prefill,work,cell=prediction
        if cutoff is None or work<=cutoff:
            at=r["arrival_100ns"]*100*scale
            offers.append((at,at+cell["ttft_ns"],prefill,work,r))
    now=index=words=0
    waiting=[]
    accepted=[]
    while index<len(offers) or waiting:
        if not waiting:
            now=max(now,offers[index][0])
        while index<len(offers) and offers[index][0]<=now:
            waiting.append(offers[index])
            index+=1
        waiting.sort(key=lambda x:priority(order,x[1],x[3],x[4]["row"]))
        _,due,prefill,work,r=waiting.pop(0)
        if now+prefill<=due:
            accepted.append(r["row"])
            words+=r["output_budget"]
            now+=work
    return dict(quarter=rows[0]["quarter"],scale=scale,accepted=accepted,tokens=words)


def main(args):
    raw=args.manifest.read_bytes()
    manifest=json.loads(raw)
    bounds_raw=args.bounds.read_bytes()
    bounds=json.loads(bounds_raw)
    if hashlib.sha256(raw).hexdigest()!=bounds["manifest_sha256"]:
        raise ValueError("native deadline table refers to another arrival trace")
    table={(c["depth"],c["upper"],c["slo"]):c for p in bounds["panels"] if p["model"]==args.family
           for c in p["deadline_table"]}
    dev=[r for r in manifest["requests"] if r["split"]=="development"]
    demands=sorted(v[1] for r in dev if (v:=cost(r,args.family,table)) is not None)
    cutoffs=[None]+[demands[ceil(len(demands)*q/100)-1] for q in (10,25,50)]
    arms=[]
    for cap in cutoffs:
        for order in ("edf","shortest"):
            windows=[simulate([r for r in dev if r["quarter"]==q],s,table,args.family,cap,order)
                     for q in (0,1) for s in (1,20)]
            arms.append(dict(cutoff_ns=cap,order=order,windows=windows,
                             predicted_successes=sum(len(w["accepted"]) for w in windows),
                             predicted_tokens=sum(w["tokens"] for w in windows)))
    best=max(arms,key=lambda a:(a["predicted_successes"],a["predicted_tokens"]))
    with args.output.open("x") as out:
        json.dump(dict(model=args.family,manifest_sha256=hashlib.sha256(raw).hexdigest(),
                       bounds_sha256=hashlib.sha256(bounds_raw).hexdigest(),
                       costs="isolated calibration median prefill and ITL, assume full announced output cap; "
                             "development-only estimates for choosing an online ordinary policy",
                       selected={k:best[k] for k in ("cutoff_ns","order")},options=arms),
                  out,allow_nan=False,separators=(",",":"))
        out.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("family",choices=("ouro","huginn"))
    for key in ("manifest","bounds","output"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
