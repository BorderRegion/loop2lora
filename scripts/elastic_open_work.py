"""Reconcile live roots, optional work, irreversible misses and native commits on real service clocks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from elastic_slot_prices import SlotPrices, band


def summarize(path, manifest, manifest_sha, prices, price_sha):
    raw=path.read_bytes()
    rows=[json.loads(l) for l in raw.splitlines()]
    header=rows[0]
    if (rows[-1]["kind"]!="complete" or header["manifest_sha256"]!=manifest_sha or
            header.get("smoke") or len(header["quarters"])!=1 or not header.get("slots")):
        raise ValueError("expected one verified multi-request arrival window")
    policy=header.get("allocation","cdb")
    if policy!="cdb" and header["slot_prices_sha256"]!=price_sha:
        raise ValueError("different slot price menu")
    source={r["row"]:r for r in manifest["requests"] if r["quarter"]==header["quarters"][0]}
    served={r["row"]:r for r in rows if r["kind"]=="served"}
    audits={r["row"]:r for r in rows if r["kind"]=="audit"}
    if set(served)!={rid for rid,r in audits.items() if r["matched"]}:
        raise ValueError("missing official verification from an actual prefill")
    owners,levels,heads,margins={},{},{},{}
    optional=Counter()
    counts=Counter()
    bands=Counter()
    paid=Counter()
    discarded=Counter()
    last=0
    first=None
    for r in rows:
        if r["kind"]=="admitted":
            rid=r["row"]
            owners[r["slot"]]=rid
            levels[rid],margins[rid],heads[rid]=[],{},0
            last=max(last,r["start_ns"])
        if r["kind"]=="prefill_yield":
            last=max(last,r["end_ns"])
        if r["kind"]!="tick":
            continue
        counts["passes"]+=1
        work=[(owners[s],v,pos-source[owners[s]]["models"]["ouro"]["tokens"]) for s,v,pos in r["work"]]
        active={rid for rid,v,i in work}
        roots={(rid,v,i) for rid,v,i in work if i==heads[rid]}
        if len(roots)!=len(active):
            raise ValueError("missing mandatory root")
        alloc=r.get("allocation")
        if alloc is not None:
            selected={(owners[s],v,i) for s,v,i in alloc["optional"]}
            if selected!=set(work)-roots:
                raise ValueError("optional award changed before dispatch")
            n=len(active)
            ceiling=prices.length(max(source[rid]["models"]["ouro"]["tokens"]+heads[rid]+1 for rid in active))
            charged=prices.length(max(pos+1 for _,_,pos in r["work"]))
            base=prices.cost(ceiling,n,n) if ceiling else None
            invoice=prices.cost(charged,len({(rid,v) for rid,v,i in work}),len(work)) if charged else None
            if (ceiling,base,invoice)!=(alloc["length_ceiling"],alloc["base_ns"],alloc["estimated_ns"]):
                raise ValueError("slot work billed under a different price")
            if selected and (base is None or 100*invoice>105*base):
                raise ValueError("unfunded allocation")
            for rid,v,i in selected:
                optional[rid]+=1
                known=[margins[rid][j] for j in range(heads[rid],i) if j in margins[rid]]
                if policy=="margin" and any(m<=.5 for m in known):
                    raise ValueError("allocated a descendant after observing a disqualifying shallow margin")
            if selected and first is None:
                before=max(last,*(served[rid]["deliveries_ns"][0] for rid in active))
                missed={}
                for rid in active:
                    client=served[rid]
                    previous=client["deliveries_ns"][:heads[rid]+1]
                    if not previous or previous[-1]>before:
                        raise ValueError("a past commit occurred in a future tick")
                    if previous[0]>client["ttft_due_ns"]:
                        missed[rid]="TTFT"
                    elif max([before-previous[-1],*[b-a for a,b in zip(previous,previous[1:])]])>client["itl_limit_ns"]:
                        missed[rid]="ITL"
                first=dict(time_lower_ns=before,active=sorted(active),already_missed=missed)
            counts["eligible_ticks"]+=int(alloc["price_allows_expansion"])
            counts["ticks_with_optional"]+=bool(selected)
        for rid,v,i in work:
            data=levels[rid]
            if i==len(data):
                data.append(0)
            if i>=len(data) or data[i]!=v or i<heads[rid] or any(k<=v for k in data[:i]):
                raise ValueError("missing input state or unfinished causal KV")
            data[i]+=1
            paid[v]+=1
        if "readouts" in r:
            decisions=[(owners[s],v,i,word,reject) for s,v,i,word,reject in r["readouts"]]
        else:
            decisions=[(rid,v,i,served[rid]["words"][i+1],False) for rid,v,i in work
                       if v+1==source[rid]["ouro_depth"]]
        for s,i,m in r.get("shallow_margins",[]):
            margins[owners[s]][i]=m
            bands[band(m)]+=1
        lost=Counter()
        for rid,v,i,word,reject in decisions:
            counts["head_reads"]+=1
            if (rid,v,i) not in work or i>=len(levels[rid]):
                raise ValueError("readout used a rolled-back state")
            if reject:
                if len(levels[rid])<=i+1:
                    raise ValueError("empty rollback")
                for visits in levels[rid][i+1:]:
                    lost.update(range(visits))
                del levels[rid][i+1:]
                margins[rid]={j:m for j,m in margins[rid].items() if j<=i}
            if v+1==source[rid]["ouro_depth"]:
                if heads[rid]!=i or served[rid]["words"][i+1]!=word:
                    raise ValueError("invalid native target commit")
                heads[rid]+=1
        if lost!=Counter({d:n for d,n in enumerate(r.get("discarded_visits",[])) if n}):
            raise ValueError("discard accounting changed")
        discarded.update(lost)
        last=r["host_return_ns"]
    if set(heads)!=set(served) or any(n!=len(served[rid]["words"])-1 for rid,n in heads.items()):
        raise ValueError("native output coverage changed")
    if sum(paid.values())-sum(discarded.values())!=sum(source[rid]["ouro_depth"]*n for rid,n in heads.items()):
        raise ValueError("unaccounted effective or discarded KV work")
    win=next(r for r in rows if r["kind"]=="window")
    return dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest(),policy=policy,arrivals=win["arrivals"],
                passed=win["fully_on_time"],drain_ns=win["drain_from_first_ns"],counts=dict(counts),
                paid_by_visit=dict(paid),discarded_by_visit=dict(discarded),shallow_margin_bins=dict(bands),
                optional_by_request=dict(optional),first_actual_optional=first,
                native=[dict(row=rid,outputs=n+1,logits=audits[rid].get("native_logits_sha"),
                             kv=audits[rid].get("native_kv_sha")) for rid,n in sorted(heads.items())])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","prices","output"):
        p.add_argument(name,type=Path)
    p.add_argument("logs",nargs="+",type=Path)
    args=p.parse_args()
    raw=args.manifest.read_bytes()
    menu=args.prices.read_bytes()
    panels=[summarize(path,json.loads(raw),hashlib.sha256(raw).hexdigest(),SlotPrices(json.loads(menu)),
                      hashlib.sha256(menu).hexdigest()) for path in args.logs]
    with args.output.open("x") as out:
        json.dump(dict(panels=panels),out,allow_nan=False,separators=(",",":"))
        out.write("\n")
