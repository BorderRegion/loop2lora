"""Locate the value of buying at the right anchor and avoiding a rejected verification suffix."""

import argparse
from dataclasses import replace
from functools import cache
import json
from pathlib import Path

from elastic_flood_service import PACKET, matched
from elastic_role_witness import client_witness, construct
from elastic_source_bound import obligations
from elastic_source_intervals import separate, time_windows
from elastic_source_program import Action, MODES, as_visits, block_width, data, fee, solo
from elastic_source_service import factory


GROUP=(14119,14122,14124,14130)


def oracle(o,ref,tape,pref,end,core,head,profiles,band,choice):
    """Fastest isolated complete path. All widths, or only the paid confidence width."""
    words=ref["words"]
    n=len(words)-1
    best=[None]*(n+1)
    parents=[None]*(n+1)
    best[0]=o.release+pref
    for i in range(n):
        if best[i] is None:
            continue
        ids,prob=tape[i]
        h=matched(ids,words[i+1:])
        cost=fee(profiles,[ref["prompt_length"]+i],band)+head[PACKET]
        if choice=="oracle_buy":
            widths=[block_width(prob,ids,o.cap-i-1,o.depth,cost,core,head)] if i+2<o.cap else []
        else:
            widths=range(2,min(n-i,h+1)+1)
        for w in (1,*widths):
            take=min(n-i,h+1,w)
            t=best[i]+o.depth*core[w]+head[w]+(cost if w>1 else 0)
            j=i+take
            if t<=min(end,o.first_due+(i+1)*o.gap) and (best[j] is None or t<best[j]):
                best[j],parents[j]=t,(i,w,take)
    if best[n] is None:
        return ()
    blocks=[]
    j=n
    while j:
        i,w,take=parents[j]
        blocks.append((i,w,take))
        j=i
    trace=[]
    for i,w,take in reversed(blocks):
        if w>1:
            trace.append(Action("draft",PACKET,PACKET,ref["prompt_length"]+i,i,0,0,False,False,0))
        for l in range(1,o.depth+1):
            done=l==o.depth
            trace.append(Action("block",w,w if done else 0,0,i,l,0,False,False,take if done else 0))
    assert best[n]==o.release+pref+sum(solo(a,core,head,profiles,band) for a in trace)
    return tuple(trace)


def trim(trace,after):
    out={a.index:a.emitted for a in trace if a.kind=="block" and a.emitted}
    adjusted=[]
    for a in trace:
        if a.kind=="block" and a.level>after:
            width=out[a.index]
            a=replace(a,width=width,heads=width if a.heads else 0)
        adjusted.append(a)
    return tuple(adjusted)


def setup(offers,end,pref,refs,tapes,shallow,core,head,profiles,band):
    causal=factory(offers,refs,tapes,shallow,core,head,profiles,band)
    os={o.row:o for o in offers}
    @cache
    def plans(r,name):
        if name.startswith("oracle"):
            return oracle(os[r],refs[r],tapes[r],pref[r],end,core,head,profiles,band,name)
        mode,_,when=name.partition("/")
        base=causal(r,mode)
        after={"start":0,"first":1,"half":os[r].depth//2}
        return trim(base,after[when]) if when else base
    return plans


def scenarios():
    full={r:["oracle_full"] for r in GROUP}
    yield "both_oracles",full
    yield "buy_oracle_confidence_width",{r:["oracle_buy"] for r in GROUP}
    for signal in ("half","first","start"):
        yield "same_choices_cut_at_"+signal,{r:[m+"/"+signal for m in MODES] for r in GROUP}
    for r in GROUP:
        yield "causal_only_"+str(r),full|{r:list(MODES)}
        yield "confidence_width_"+str(r),full|{r:["oracle_buy"]}


def main(output):
    refs,tapes,shallow,panels,core,head,profiles,_=data()
    _,pop,end,_,pref=panels[0]
    os=[o for o in pop if o.row in GROUP]
    by={o.row:o for o in os}
    results={}
    for band in ("flat","2048_tail"):
        plans=setup(os,end,pref,refs,tapes,shallow,core,head,profiles,band)
        report={}
        for label,choices in scenarios():
            choices={r:[m for m in names if plans(r,m)] for r,names in choices.items()}
            allowed,local=obligations(os,end,pref,refs,plans,core,head,profiles,band,choices)
            outcome=dict(solo_exclusions=sorted(set(GROUP)-set(allowed)))
            report[label]=outcome
            if len(allowed)!=len(os):
                continue
            rows=[allowed[o.row] for o in os]
            cuts,bags=time_windows(rows,by,plans,pref,end,core,head,profiles,band,1)
            outcome["cuts"]=cuts
            best=[min(allowed[o.row]["programs"],key=lambda m:local[o.row]["programs"][m]["private_solo_ns"])
                  for o in os]
            for backend in ("split","mix"):
                cert=separate(rows,cuts,bags,core,profiles,backend)
                result=dict(certificate=cert)
                outcome[backend]=result
                if cert:
                    continue
                progs=[as_visits(o,plans(o.row,m),pref[o.row],end,core,head,profiles,band,for_search=True)
                       for o,m in zip(os,best,strict=True)]
                order,peak=construct(os,progs,end,core,head,profiles["fastest"],"overlap" if backend=="mix" else "split",
                                     16,None if band=="flat" else profiles)
                result.update(modes=best,furthest=peak)
                if order:
                    result.update(actions=order,clients=client_witness(order,os,progs,end))
                elif backend=="mix" and "actions" in outcome["split"]:
                    # The candidate can always decline to co-issue and execute a split witness.
                    result["ordinary_fallback"]=True
        results[band]=report
    with output.open("x") as f:
        json.dump(dict(group=GROUP,panels=results,scope="Fixed causal choices with an exact prefix cut, "
                       "or isolated fastest choices under a named hindsight permission; no outcome is known by a live service."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
