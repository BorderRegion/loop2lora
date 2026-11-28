"""Value a next mask packet that can first see complete prefix KV during the target's last visit."""

import argparse
from itertools import accumulate
import json
import operator
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_flood_service import PACKET, matched
from elastic_role_inputs import OUT
from elastic_role_prices import MERGED, cohorts, fast_prices, read_inputs, solo_curve


def extra(k, fee, core, head):
    # Two distinct weight sets and different reductions. Full Core overlap is a
    # favorable hypothesis. The output head still pays the combined width price.
    return max(0,fee-core[k])+head[k+PACKET]-head[k]


def earliest(gold,tape,depth,core,head,fee):
    n=len(gold)-1
    blank=[0]*(n+1)
    cached=[0]*(n+1)
    choice={}
    stand=fee+head[PACKET]
    for i in reversed(range(n)):
        h=matched(tape[i][0],gold[i+1:])
        simple=depth*core[1]+head[1]
        options=[]
        for k in range(1,min(h+1,n-i)+1):
            block=depth*core[k]+head[k]
            options.append((block+blank[i+k],k,False))
            if k <= h and i+k < n:
                options.append((block+extra(k,fee,core,head)+cached[i+k],k,True))
        cached[i],k,ahead=min(options)
        choice[i,True]=(k,ahead,False)
        if simple+blank[i+1] <= stand+cached[i]:
            blank[i]=simple+blank[i+1]
            choice[i,False]=(1,False,False)
        else:
            blank[i]=stand+cached[i]
            choice[i,False]=(k,ahead,True)
    i=0
    saved=False
    events=[]
    while i<n:
        k,ahead,bought=choice[i,saved]
        events.append([i,k,bought,ahead])
        i,saved=i+k,ahead
    return dict(ns=blank[0],events=events)


def causal(ref, tape, core, head, fee, adaptive):
    n=len(ref["words"])-1
    i, cooldown, cached = 0,0,False
    cost_plain=cost_pipeline=attempts=used=0
    stand=fee+head[PACKET]
    steps=[]
    while i<n:
        remaining=ref["cap"]-i-1
        use=remaining>1 and (cached or cooldown==0)
        if not use:
            duration=ref["depth"]*core[1]+head[1]
            cost_plain+=duration
            cost_pipeline+=duration
            cooldown=max(0,cooldown-1)
            steps.append([i,1,False,False,False,1])
            i+=1
            continue
        words,probs=tape[i]
        prefix=list(accumulate(probs,operator.mul))
        limit=min(PACKET,remaining)
        if 0 in words:
            limit=min(limit,words.index(0)+2)
        k=max(range(1,limit+1),key=lambda w:(1+sum(prefix[:w-1]))/
              (stand+ref["depth"]*core[w]+head[w]))
        duration=ref["depth"]*core[k]+head[k]
        cost_plain+=stand+duration
        cost_pipeline+=duration + (0 if cached else stand)
        used+=cached
        # The k-th predicted token must also match the target's bonus draw.
        # Only confidence and announced remaining capacity are available here.
        ahead=k<PACKET and k+1<remaining and 0 not in words[:k] and prefix[k-1]*stand>extra(k,fee,core,head)
        if ahead:
            cost_pipeline+=extra(k,fee,core,head)
            attempts+=1
        h=matched(words,ref["words"][i+1:])
        delivered=min(k,h+1,n-i)
        keep=ahead and h>=k and i+k<n
        steps.append([i,k,True,ahead,keep,delivered])
        i+=delivered
        cached=keep
        if adaptive and delivered == 1 and not cached:
            cooldown=2
    assert used==sum(x[4] for x in steps)
    return dict(ordinary_ns=cost_plain,overlap_ns=cost_pipeline,attempts=attempts,used=used,steps=steps)


def main(output):
    refs,tapes,_=read_inputs()
    _,core,head=cohorts(refs)
    fee=fast_prices()[0]["fastest"][1]
    report={}
    for rid,tape in tapes.items():
        r=refs[rid]
        normal=solo_curve(r["words"],tape,r["depth"],core,head,fee+head[PACKET])["ns"]
        free=solo_curve(r["words"],tape,r["depth"],core,head,0)["ns"]
        best=earliest(r["words"],tape,r["depth"],core,head,fee)
        assert free<=best["ns"]<=normal
        schedules={p:causal(r,tape,core,head,fee,p=="short_pause") for p in ("always","short_pause")}
        assert all(s["ordinary_ns"]>=normal and s["overlap_ns"]>=best["ns"] for s in schedules.values())
        report[rid]=dict(successors=len(tape),native_ns=len(tape)*(r["depth"]*core[1]+head[1]),
                         oracle_separate_ns=normal,oracle_free_ns=free,oracle_last_visit=best,online=schedules)
    with output.open("x") as f:
        json.dump(dict(source=digest(MERGED),packet_core_ns=fee,packet_head_ns=head[PACKET],streams=report,
                       scope="Fixed target words, optimistic physical last-visit overlap, only same-request roots. "
                             "A speculative child is used only after all k positions including the bonus match. "
                             "Hindsight prices and closed single-request time are separate from open-loop SLO."),f,
                  separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
