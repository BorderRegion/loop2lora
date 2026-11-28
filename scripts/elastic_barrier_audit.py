"""Verify the rational exclusion, all client clocks, and source/visit invoices without rerunning a solver."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations_with_replacement, permutations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elastic_barrier_cohorts import audit_actions
from elastic_barrier_work import ACCOUNTS, MS, build
from elastic_deadline_programs import evidence, read
from elastic_insertion_clock import inputs
from elastic_source_program import fee
from elastic_whole_inputs import CAPACITY, full_window, outcome, prices


def dual_or_primal(path):
    info=read(path)["result"]
    assert info["status"]==0
    lp,_,_,_,_=build(info["mode"],info.get("guest_upper"),info.get("checkpoint_selection"))
    eq,le=lp.matrix(lp.eq),lp.matrix(lp.ub)
    x=np.zeros(len(lp.cost))
    for i,v in info["primal"]:
        assert x[i]==0
        x[i]=v
    err=max(np.max(abs(eq@x-lp.rhs)),np.max(le@x-lp.limit),np.max(-x),np.max(x-lp.upper))
    assert err<1e-5 and abs(np.dot(lp.cost,x)-info["overtime_ms"])<1e-6
    result=dict(primal_entries=len(info["primal"]),max_violation=float(err))
    if "dual_scale" not in info:
        assert info["overtime_ms"]==0
        return result
    q=info["dual_scale"]
    def units(v):
        approx=float(v)*MS
        value=round(approx)
        assert abs(approx-value)<0.001
        return value
    station=[units(v)*q for v in lp.cost]
    rhs=0
    for matrix,bounds,terms,inequality in ((eq,lp.rhs,info["equality_dual"],False),
                                            (le,lp.limit,info["inequality_dual"],True)):
        assert len({i for i,_ in terms})==len(terms)
        for i,y in terms:
            assert not inequality or y<=0
            rhs+=units(bounds[i])*y
            for pos in range(matrix.indptr[i],matrix.indptr[i+1]):
                station[matrix.indices[pos]]-=units(matrix.data[pos])*y
    corners=sum(units(u)*min(0,z) for z,u in zip(station,lp.upper,strict=True))
    cert=(rhs*MS+corners)//(MS*q)
    assert cert==info["certified_overtime_ns"] and 0<cert<=info["overtime_ms"]*MS
    return result|dict(certified_overtime_ns=cert)


def verify_paths(path, p, order, offers, accounts):
    src=read(path)
    free=src["mode"]=="all_free"
    sources=dict(offers)
    for key,v in accounts["guests"].items():
        r=int(key)
        sources[r]=dict(copy=v["copy"],mask=v["mask"] if v["mask"] is not None else [12]*v["horizon"],
                        horizon=v["horizon"])
    w=src["witness"]
    ready=Counter()
    progress={}
    paid=set()
    read_draft=set()
    admitted=[]
    now=0
    for stop,name,info in w["events"]:
        if name=="prefill":
            o=p.by[info]
            now=max(now,o.release)+p.pref[info]
            assert now<=o.first_due
            admitted.append(info)
        else:
            assert len(info)==len({r[0] for r in info})
            target=head=0
            bands=[]
            for r,i,_,width,h,band,emits in info:
                assert r in admitted and i==ready[r]
                k=(r,i)
                head+=h
                target+=width
                if band:
                    assert not free and not width and not h and k not in paid
                    assert band==(128 if p.by[r].prompt+i<=128 else 512 if p.by[r].prompt+i<=512 else 2048)
                    bands.append(band)
                    paid.add(k)
                elif not width and not emits:
                    assert h==13 and k in paid
                    read_draft.add(k)
                if width:
                    old,count=progress.get(k,(width,0))
                    assert old==width and count<p.by[r].depth
                    allowed=sources[r]["copy"][i]
                    if free or k in read_draft:
                        allowed=max(allowed,sources[r]["mask"][i])
                    assert width<=allowed+1
                    progress[k]=width,count+1
                if emits:
                    assert progress.pop(k)==(emits,p.by[r].depth)
                    assert free or h==emits
                    assert stop<=p.by[r].first_due+(i+1)*p.by[r].gap
                    ready[r]+=emits
            assert target+13*len(bands)<=64 and head<=64
            now+=max(p.core[target], fee(p.profiles,bands,"2048_tail") if bands else 0)+p.head[head]
        assert now==stop
    assert admitted==order and not progress and now==w["finish_ns"]<=accounts["deadline_ns"]
    assert dict(ready)=={r:sources[r]["horizon"] for r in w["covered_work_owners"]}
    return dict(successors=dict(ready),paid_drafts=len(paid),finish_ns=now,
                covered_work_owners=w["covered_work_owners"])


def main(directory):
    models={p.stem:dual_or_primal(p) for p in sorted(directory.glob("bound-*.json"))}
    p,order,_,offers=evidence()
    valid=[]
    for seq in permutations(order):
        t=0
        for r in seq:
            t=max(t,p.by[r].release)+p.pref[r]
            if t>p.by[r].first_due:
                break
        else:
            valid.append(list(seq))
    old=read(Path("evidence/225/prices.json"))["study"]
    assert sorted(valid)==sorted(old["orders"]) and len(valid)==2
    other=next(i for i,v in enumerate(old["orders"]) if v!=order)
    c=old["worlds"]["earliest"]["13"][other]
    a,b=c["interval"]
    other_excess=c["demand_ns"]-(b-a-c["prefill_ns"])
    assert c["kind"]=="sequential" and other_excess*10**6==c["excess_scaled"]>0
    accounts=read(ACCOUNTS)
    # Dropping other owners from a call must not increase the projected draft
    # price. Four complete 13-position packets fit in a 64-position call.
    for n in range(1,5):
        for bands in combinations_with_replacement((128,512,2048),n):
            for j in range(n):
                booked=fee(p.profiles,bands,"2048_tail")
                subset=bands[:j]+bands[j+1:]
                assert (fee(p.profiles,subset,"2048_tail") if subset else 0)<=booked
    horizons={r:o["horizon"] for r,o in offers.items()}
    horizons.update({int(r):v["horizon"] for r,v in accounts["guests"].items()})
    # Even one paid draft, its head and a target head per successor fit the
    # packing-flow multiplicity limit, with every native visit separate.
    operations=sum(n*(p.by[r].depth+3) for r,n in horizons.items())
    assert operations<1024
    checked={k:verify_paths(directory/(k+".json"),p,order,offers,accounts) for k in ("paths-given","paths-paid")}
    ordinary=read(directory/"ordinary.json")["panels"]
    work=defaultdict(list)
    with gzip.open(directory/"ordinary-actions.jsonl.gz","rt") as f:
        for line in f:
            key,*action=json.loads(line)
            work[key].append(action)
    refs,_,core,head,_,_,observed,_=inputs()
    counts={}
    for key,rec in ordinary.items():
        quarter=int(key[1])
        stream=full_window(quarter,1)
        panel=SimpleNamespace(by={o.row:o for o in stream}, pref=prices(stream,observed,"paid"),core=core,head=head,
                              capacity=read(CAPACITY))
        sizes={r:outcome(panel.by[r],refs,"cap") for r in rec["order"]}
        assert sizes=={int(k):v for k,v in rec["lengths"].items()}
        clock=audit_actions(panel,rec["order"],sizes,work[key],rec["quantum"])
        assert json.loads(json.dumps(clock))==rec["clients"]
        counts[key]=len(rec["order"])
    extra={}
    for q in (2,3):
        report=read(directory/f"add{q}.json")
        extra[q]=dict(trials=len(report["trials"]),positive=len(report["winners"]))
    assert all(v["positive"]==0 for v in extra.values())
    g=accounts["guests"]["16114"]
    with Path("evidence/223/native.jsonl").open() as raw:
        native=next(v for v in map(json.loads,raw) if v.get("kind")=="native" and v["row"]==16114)
    assert g["words"]==native["words"][:len(g["words"])]
    quartet=[dict(anchor=i,copy_matches=g["copy"][i],needed_draft_prefix=native["words"][i+1:i+2+g["copy"][i]])
             for i in range(4)]
    assert all(v==0 for v in read(directory/"bound-conflict-late.json")["result"]["guest_upper"][:4])
    assert models["bound-conflict-late"]["certified_overtime_ns"]>0
    with (directory/"audit.json").open("x") as f:
        json.dump(dict(calendar_bounds=models,maximum_individual_operations=operations,
                       other_prefill_order_excess_ns=other_excess,possible_prefill_orders=valid,
                       prefix_witnesses=checked,whole_window_ordinary=counts,ordinary_additions=extra,
                       necessary_disjunction_for_16114=quartet),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    main(parser.parse_args().directory)
