"""Recompute model matches, joint bills and the last-start side of both decisive boundaries."""
import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_deadline_graph import graph
from elastic_deadline_physics import Prices
from elastic_deadline_programs import BASE, DRIVERS, NATIVE, RAW, evidence, read
from elastic_source_program import fee


def reverse(lib,p,order,graphs,tariff,end):
    a64=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    a32=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    call=ctypes.CDLL(str(lib.resolve())).latest_deadline_start
    call.argtypes=[a64,ctypes.c_int,a32,a32,a64,ctypes.c_int,a32,a64,ctypes.c_int,
                   a32,a64,ctypes.c_int,a64,ctypes.c_int,ctypes.c_int64]
    call.restype=ctypes.c_int64
    kinds=((0,0,0),*sorted({edge.kind for _,arcs in graphs for edge in arcs}))
    args=[]
    for n,arcs in graphs:
        degree=np.bincount([e.source for e in arcs],minlength=n)
        offsets=np.asarray([0,*np.cumsum(degree)],dtype=np.int32)
        records=np.asarray([(e.target,kinds.index(e.kind),e.due,0) for e in arcs],dtype=np.int64)
        args.extend((offsets,records,n))
    pref=np.asarray([(p.by[r].release,p.pref[r],p.by[r].first_due) for r in order],dtype=np.int64)
    gates=np.asarray([order.index(r) for r in DRIVERS],dtype=np.int32)
    return call(pref,len(order),gates,*args,tariff.table(kinds,True),len(kinds),end)


def invoice(rec,p,order,offers,percent,heads="pooled",detached=False):
    now=issued=mixed=0
    paid=set()
    pending={}
    completed=Counter()
    loops=Counter()
    vocabulary={}
    ready={r:[] for r in order}
    margin=[]
    charges=Counter()
    for time,kind,details in rec["events"]:
        if kind=="prefill":
            r=details
            assert r==order[issued]
            now=max(now,p.by[r].release)+p.pref[r]
            assert now<=p.by[r].first_due
            ready[r].append(now)
            issued+=1
        else:
            histories=[]
            width=read_width=draft_heads=0
            for r,i,method,w,h,band,emits in details:
                assert r in order[:issued] and i==completed[r]
                if method=="buy":
                    assert not loops[r] and r not in paid and r not in pending
                    histories.append(p.by[r].prompt+i)
                    if detached: pending[r]=i
                    else: paid.add(r)
                    assert w==0 and band and h==(0 if detached else 13) and not emits
                    charges["draft_calls"]+=1
                    draft_heads+=h
                elif method=="draft_read":
                    assert detached and pending.pop(r)==i and h==13 and not emits and not w and not band
                    paid.add(r)
                    draft_heads+=h
                elif method.endswith("_read"):
                    benefit=method.removesuffix("_read")
                    assert detached and vocabulary.pop(r)==(benefit,h) and h==emits and not w and not band
                else:
                    assert not band and w>=1
                    if method=="native": assert w==1
                    elif method=="copy": assert offers[r]["copy"][i]>=w-1
                    elif method=="mask": assert r in paid and offers[r]["mask"][i]>=w-1
                    else: raise ValueError(method)
                    if loops[r]==0: vocabulary[r]=(method,w)
                    assert vocabulary[r]==(method,w)
                    loops[r]+=1
                    if loops[r]==p.by[r].depth:
                        assert h==(0 if detached else w) and emits==h
                        loops[r]=0
                        paid.discard(r)
                        if not detached: vocabulary.pop(r)
                    else: assert h==emits==0
                width+=w
                read_width+=h
                if emits:
                    assert time<=p.by[r].first_due+(i+1)*p.by[r].gap
                    margin.append(p.by[r].first_due+(i+1)*p.by[r].gap-time)
                    ready[r].extend([time]*emits)
                    completed[r]+=emits
            assert width+13*len(histories)<=64 and read_width<=64
            draft=fee(p.profiles,histories,"2048_tail") if histories else 0
            core=p.core[width]
            overlap=min(core,draft)*percent//100
            head=(p.head[draft_heads]+p.head[read_width-draft_heads]) if heads=="separated" else p.head[read_width]
            if heads=="free":head=0
            now+=core+draft+head-overlap
            charges.update(target_ns=core,draft_ns=draft,head_ns=head,hidden_core_ns=overlap)
            mixed+=bool(core and draft)
        assert now==time
    assert issued==len(order) and not paid and not pending and not vocabulary and not any(loops.values())
    assert now==rec["finish_ns"]
    peaks={}
    for r,dates in ready.items():
        o=p.by[r]
        # Publishing each ready word at its absolute latest time realizes the client's gap contract.
        assert all(t<=o.first_due+i*o.gap for i,t in enumerate(dates))
        peaks[r]=max((i+1-max(0,1+(t-o.first_due)//o.gap) for i,t in enumerate(dates)),default=0)
        assert peaks[r]<=32
    return dict(finish_ns=now,charges=dict(charges),mixed_beats=mixed,peak_buffer=peaks,
                minimum_decode_slack_ns=min(margin,default=None))


def main(lib,out):
    p,order,_,offers=evidence()
    directory=RAW.parent
    measure=read(directory/"measure.json")
    front=read(directory/"frontier.json")
    physics=read(directory/"physics.json")
    separate=read(directory/"readouts.json")
    native={r["row"]:r["words"] for r in map(json.loads,NATIVE.read_bytes().splitlines()) if r["kind"]=="native"}
    raw=list(map(json.loads,RAW.read_bytes().splitlines()))
    checks=[]
    for r in DRIVERS:
        vals=[]
        for entry in raw:
            if entry.get("row")==r and entry["kind"]=="proposals":
                for i,ids in enumerate(entry["ids"],entry["first"]):
                    gold=native[r][i+1:i+1+len(ids)]
                    n=next((j for j,(a,b) in enumerate(zip(ids,gold)) if a!=b),len(gold))
                    vals.append(n)
        assert vals==offers[r]["mask"]
        checks.extend(vals)
    assert sum(1 for r in raw if r["kind"]=="previous_run_control" and r["same_ids_and_scores"]==96)==1
    assert sum(1 for r in raw if r["kind"]=="future_control" and r["equal_prefix_tensors"]==48)==1
    full=front["arms"]["mix"]["full"]
    bills={"pooled_100":invoice(full,p,order,offers,100)}
    for h,s in physics["overlap"].items():
        bills[h]=invoice(s["first_witness"],p,order,offers,s["minimum_percent"],h)
    pct=separate["minimum_integer_percent"]
    bills["detached"]=invoice(separate["boundary"],p,order,offers,pct,detached=True)
    assert not front["arms"]["split"]["full"]["possible"] and front["arms"]["split"]["minimal"]==[37,21,18]
    horizons=[offers[r]["horizon"] for r in DRIVERS]
    validations={}
    for detached,threshold in ((False,physics["overlap"]["pooled"]["minimum_percent"]),(True,pct)):
        gs=[graph(p.by[r],offers[r],n,detached) for r,n in zip(DRIVERS,horizons,strict=True)]
        for ratio in (threshold-1,threshold):
            t=reverse(lib,p,order,gs,Prices(p,ratio,"pooled"),physics["deadline_ns"])
            assert (t>=0)==(ratio>=threshold)
            validations[f"{'detached' if detached else 'terminal'}_{ratio}"]=t
    with out.open("x") as f:
        json.dump(dict(sources={a:digest(directory/a) for a in ("drafts.jsonl","measure.json","frontier.json",
                           "physics.json","readouts.json")},native_anchors=len(checks),correct_first=sum(n>0 for n in checks),
                       primary=measure["primary"],feasible_clock_invoices=bills,independent_reverse_latest_ns=validations,
                       scope="Reverse transitions and monetary/causal replays are independent of the forward solver. "
                             "No omitted decoder work is charged to the local witnesses."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.library,args.output)
