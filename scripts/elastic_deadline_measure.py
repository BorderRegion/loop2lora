"""Test the actual five predictions, all correct early blocks, and the larger three-prefix window."""
import argparse
from itertools import product
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_deadline_programs import (
    BASE, RAW, DRIVERS, Block, Calendars, Step, INF, cheapest, evidence, fixed, operations, read, tilings,
)
from elastic_matched_evidence import min_blocks


def native(n):
    return [Block("native",1,1)]*n


def compact(blocks):
    return [[b.source,b.width,b.delivered] for b in blocks]


def best_witness(found, modes, clock, schedules):
    for key, value in modes.items():
        if value is not None:
            found[key]["count"]+=1
            if found[key]["best"] is None or value["finish_ns"]<found[key]["best"]["clock"]["finish_ns"]:
                found[key]["best"]=dict(programs=[compact(s) for s in schedules],clock=value)
    clock.append([modes["split"] is not None,modes["mix"] is not None])


def main(library, output):
    p, order, stage, offers=evidence()
    solve=Calendars(p,library)
    modes=("split","mix")
    driver,other,third=DRIVERS
    t=stage["first_impossible_event_ns"]
    old=read(BASE/"rescue.json")
    booked=old["mandatory_prefills"]
    h=[n>0 for n in offers[driver]["mask"][:8]]
    early=h[0] or h[1]
    predicted=dict(split=early and (h[5] or h[6]),mix=early and (h[5] or h[6] or h[7]))
    result={}

    def clocks(rows, schedule, pref):
        seq=[operations(p.by[r],s) for r,s in zip(rows,schedule,strict=True)]
        return {mode:solve.solve(seq,rows,pref,mode=="mix") for mode in modes}

    def empty_result():
        return {mode:dict(count=0,best=None) for mode in modes}

    def direct(r, n, w):
        return fixed(offers[r],p.by[r],n,w)

    for domain, cap in (("one_successor",1),("all_correct",12)):
        clipped=offers[driver]|dict(mask=[min(x,cap) for x in offers[driver]["mask"]])
        checked=[]
        found=empty_result()
        for blocks in tilings(clipped,9,("mask",)):
            schedules=[blocks,native(3),[]]
            best_witness(found,clocks(DRIVERS,schedules,booked),checked,schedules)
        result[domain]=dict(legal=len(checked),modes=found)
    assert {mode:bool(result["one_successor"]["modes"][mode]["count"]) for mode in modes}==predicted
    # Purely online local choice: verify a fixed width even when it includes wrong candidates.
    paid={}
    for w in (2,4,8,13):
        s=[direct(driver,9,w),native(3),[]]
        paid[str(w)]=dict(programs=[compact(b) for b in s],clocks=clocks(DRIVERS,s,booked))

    # This third stream really owes five successors by the same event. Unknown proposals are granted free.
    incumbent=16114
    extra=(t-p.by[incumbent].first_due)//p.by[incumbent].gap
    assert extra==5 and all(n==0 for n in offers[other]["mask"][:2])
    trio=(driver,other,incumbent)
    found=empty_result()
    checked=[]
    for donor, incumbent_blocks in product(tilings(offers[driver],9,("mask",)),
                                           tilings({"gift":[12]*extra},extra,("gift",))):
        s=[donor,native(3),incumbent_blocks]
        best_witness(found,clocks(trio,s,booked),checked,s)
    incumbent_test=dict(rows=trio,quota=[9,3,extra],legal=len(checked),modes=found)

    horizons=[offers[r]["horizon"] for r in DRIVERS]
    whole={}
    # Any prefix can independently take its minimum number of blocks. Other positions and reads are free.
    free=[]
    for r,horizon in zip(DRIVERS,horizons,strict=True):
        hits=[max(x,y) for x,y in zip(offers[r]["mask"],offers[r]["copy"],strict=True)]
        least,_=min_blocks([{"matched":n} for n in hits],horizon)
        ops=[]
        for i in range(1,horizon+1):
            if least[i]>least[i-1]:
                for level in range(p.by[r].depth):
                    due=p.by[r].first_due+i*p.by[r].gap if level+1==p.by[r].depth else INF
                    ops.append(Step((1,0,0),due))
        free.append(ops)
    relaxed=solve.solve(free,DRIVERS,order,True)
    candidates={"native":[native(h) for h in horizons]}
    for width in (2,4,8,13):
        candidates[f"fixed_{width}"]=[direct(r,h,width) for r,h in zip(DRIVERS,horizons,strict=True)]
    for sources in (("copy",),("mask",),("copy","mask")):
        name="_".join(sources)
        candidates["solo_"+name]=[cheapest(p,r,offers[r],h,sources) for r,h in zip(DRIVERS,horizons,strict=True)]
    # The fixed earliest favorable purchases from E225 cost the same in each arm. Allow native and copy later.
    for left,right in product((0,1),(5,6,7)):
        if not(h[left] and h[right]):
            continue
        s=[]
        i=0
        while i<8:
            b=Block("mask",2,2) if i in (left,right) else Block("native",1,1)
            s.append(b)
            i+=b.delivered
        s.extend(cheapest(p,driver,offers[driver],horizons[0],("copy","mask"),start=i))
        candidates[f"early_{left}_{right}"]=[s,*candidates["solo_copy_mask"][1:]]
    for name,schedules in candidates.items():
        whole[name]=dict(programs=[compact(s) for s in schedules],clocks=clocks(DRIVERS,schedules,order))
    with output.open("x") as stream:
        json.dump(dict(sources={str(p):digest(p) for p in (RAW,BASE/"rescue.json",BASE/"cutoff.json",BASE/"critical.json")},
                       primary={str(i):int(h[i]) for i in (0,1,5,6,7)},matches=offers,cutoff_ns=t,
                       early_orders=booked,all_orders=order,rows=DRIVERS,predicted=predicted,early=result,
                       direct=paid,with_incumbent=incumbent_test,three_prefixes=dict(horizons=horizons,
                       free=relaxed,programs=whole),scope="Same real CPU proposals and archived target sequences. "
                       "Numbers are conditional on the cost model, fixed roster, order and stated free work. "
                       "Local choices and interleavings can use hindsight."),stream,separators=(",",":"))
        stream.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.library,args.output)
