"""Replay full native reservations with a response block verified during, or after, its own prefill."""
import argparse
import ctypes
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elastic_barrier_cohorts import search
from elastic_insertion_clock import inputs
from elastic_prefill_sources import MAX_INPUTS, correct, read, write
from elastic_source_audit import deliver
from elastic_whole_inputs import CAPACITY, event_writer, full_window, outcome, prices


def packet(source, stage, data, count, cap):
    """Return (issued target positions, verified successors). Keep every wrong charged position."""
    words=data["known_words"]
    if not cap or source=="native":
        return 0,0
    if source=="perfect":
        return cap,cap
    if source=="pooled":
        # Give both placements a hindsight choice of all three literal
        # sources and waive every wrong or unobserved proposed input.
        verified=max(packet(s,stage,data,count,cap)[1] for s in ("copy","upstream","majority"))
        return verified,verified
    lookup=data["upstream"] if source=="upstream" else data["lookup"]
    if stage in ("prefill","head_joint","head_after"):
        draft=data["majority_arrival"] if source=="majority" else lookup["arrival"]
        draft=draft[:cap]
        return len(draft),min(count-1,correct(draft,words))
    if count==1:
        return 0,0
    if not words:
        return (1 if stage=="post_oracle" else cap),1
    arrival=data["majority_arrival"] if source=="majority" else lookup["arrival"]
    updated=data["majority_after_first"] if source=="majority" else lookup["after_first"]
    updated=updated[:cap-1]
    actual=1+correct(updated,words[1:])
    if stage=="post_oracle":
        # Same prefill proposals remain available after the true first word;
        # also permit an updated proposal and perfect truncation of wrong rows.
        actual=max(actual,1+correct(arrival[1:cap],words[1:]))
        return actual,actual
    return 1+len(updated),actual


def plans(panel,refs,source_data,source,stage,width):
    openings,details={},{}
    for r,o in panel.by.items():
        n=outcome(o,refs,"cap")
        cap=min(o.cap-1,width)
        if source=="perfect" or stage=="post_oracle":
            cap=min(cap,n-1)
        w,bonus=packet(source,stage,source_data[str(r)],n,cap)
        bonus=min(bonus,n-1)
        cost=o.depth*panel.core[w]+panel.head[w]
        post=cost if stage.startswith("post") else 0
        before=0
        if stage=="head_joint":
            before=panel.head[w+1]-panel.head[1]
        if stage=="head_after":
            # Once this client's actual first token is known a mismatching
            # first candidate invalidates the entire suffix before any head.
            first=source_data[str(r)]["known_words"][:1]
            post=0 if first and not bonus else panel.head[w]
        openings[r]=(before,post,bonus)
        details[r]=dict(issued=w,verified_successors=bonus,separate_ns=cost,
                        observed_prefix_length=len(source_data[str(r)]["known_words"]))
    return openings,details


def fixed_publications(panel,lengths,actions):
    ready={}
    levels={}
    for kind,start,end,item in actions:
        if kind=="core":
            for r in item:
                levels[r]+=4
                if levels[r]%panel.by[r].depth==0:
                    ready[r].append(end)
        else:
            r,first,num=item if kind=="opening" else (item,end,0)
            ready[r]=[first]+[end]*num
            levels[r]=0
    assert all(len(ready[r])==n for r,n in lengths.items())
    return {r:deliver(ts,panel.by[r])[0] for r,ts in ready.items()}


def tariff_limit(panel,details,actions,lengths):
    sent=fixed_publications(panel,lengths,actions)
    # Each job retains its original start as a lower bound. Work shifts only
    # later, so the buffer cannot increase at the fixed original send times.
    def fits(ppm):
        now=0
        paid=[]
        levels={}
        produced={}
        for kind,start,end,item in actions:
            now=max(now,start)+end-start
            if kind=="core":
                for r in item:
                    levels[r]+=4
                    if levels[r]%panel.by[r].depth==0:
                        if now>sent[r][produced[r]]:
                            return False,paid
                        produced[r]+=1
            else:
                r,_,num=item if kind=="opening" else (item,end,0)
                charge=(details[r]["separate_ns"]*ppm+999999)//1000000
                now+=charge
                paid.append([r,charge])
                if now>sent[r][0]:
                    return False,paid
                levels[r],produced[r]=0,num+1
        return True,paid
    lo,hi=0,1_000_001
    assert fits(lo)[0]
    while hi-lo>1:
        mid=(lo+hi)//2
        if fits(mid)[0]:
            lo=mid
        else:
            hi=mid
    assert lo==1_000_000 or not fits(lo+1)[0]
    return dict(ppm_of_separate_charge=lo,per_request_ns=fits(lo)[1],
                limited_to_full_separate_charge=lo==1_000_000)


def main(lib,sources,quarter,output):
    refs,_,core,head,_,_,observed,_=inputs()
    seen=read(sources)["held"]
    jobs=full_window(quarter,1)
    panel=SimpleNamespace(by={o.row:o for o in jobs},pref=prices(jobs,observed,"paid"),
                          core=core,head=head,capacity=read(CAPACITY))
    candidates=[o.row for o in jobs if o.release+panel.pref[o.row]<=o.first_due]
    buf=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    fn=ctypes.CDLL(str(lib.resolve())).native_opening_cohort
    fn.argtypes=[buf,ctypes.c_int,buf,buf,buf,ctypes.c_int,ctypes.c_int,ctypes.c_int,buf]
    fn.restype=ctypes.c_int64
    configs=[("native","prefill",0)]
    for src in ("copy","majority","upstream","pooled"):
        configs.extend((src,stage,MAX_INPUTS) for stage in ("prefill","post_issued","post_oracle","head_joint","head_after"))
    configs.extend(("perfect",stage,w) for w in (1,2,3,4,8,12) for stage in ("prefill","post_oracle"))
    configs.extend(("perfect",stage,w) for w in (3,8,12) for stage in ("head_joint","head_after"))
    results={}
    with event_writer(output.with_name(output.stem+"-actions.jsonl.gz")) as log:
        for src,stage,width in configs:
            key=f"{src}/{stage}/{width}"
            opening,details=plans(panel,refs,seen,src,stage,width)
            found,actions=search(panel,refs,candidates,fn,10,4,opening)
            selected=found["order"]
            found["opening"]={r:details[r] for r in selected}
            found["observed_prefill"]=[r for r in selected if r in observed]
            if src=="native":
                legacy=read(Path("evidence/230/ordinary.json"))["panels"][f"q{quarter}/full/loop4"]
                for field in ("order","levels","lengths","clients","unique_groups_tried"):
                    assert json.loads(json.dumps(found[field]))==legacy[field]
            elif stage=="prefill":
                found["fixed_publication_tolerance"]=tariff_limit(panel,details,actions,found["lengths"])
            results[key]=found
            for step in actions:
                log.write(json.dumps([key,*step],separators=(",",":"))+"\n")
    write(output,dict(quarter=quarter,offered=len(jobs),panels=results,
                      scope="Hindsight cohort and order. Target and head prices from S4000. Each prefill price "
                      "is matched by request if available, otherwise the development price. Core work on the "
                      "extra prefill inputs is given for free; the head_* arms charge their extra output heads. Falling back to native "
                      "is available to all policies. Successful calendars are lower bounds within these assumptions."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library",type=Path)
    cli.add_argument("sources",type=Path)
    cli.add_argument("quarter",type=int,choices=(2,3))
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    main(a.library,a.sources,a.quarter,a.output)
