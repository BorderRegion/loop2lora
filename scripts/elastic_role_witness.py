"""Try to realize surviving priced cohorts using full, buffered client timelines."""

import argparse
from dataclasses import dataclass
from functools import cache
from itertools import combinations
import json
from pathlib import Path

from elastic_entry_wave import buffered_delivery
from elastic_flood_service import PACKET, isolated
from elastic_mixed_draft_bound import CAP
from elastic_role_prices import OUT, cohorts, fast_prices, history_fee, read_inputs


@dataclass(frozen=True)
class Visit:
    kind: str
    width: int
    out: int
    head: int
    ns: int
    history: int=0


def program(o,ref,tape,end,pref,core,head,fees,bands):
    words=ref["words"]
    def fee(i):
        return history_fee(fees,[ref["prompt_length"]+i],bands)
    result=isolated(o,end,pref,words,tape,core,head,fee,"actual")
    if result["finish_ns"] is None:
        return None
    events=[Visit("prefill",0,1,0,pref)]
    dues=[o.first_due]
    root=0
    for k in result["blocks"]:
        due=o.first_due+(root+1)*o.gap
        if k>1:
            events.append(Visit("draft",PACKET,0,PACKET,fee(root)+head[PACKET],ref["prompt_length"]+root))
            dues.append(due)
        for visit in range(o.depth):
            final=visit+1==o.depth
            events.append(Visit("verify",k,k if final else 0,k if final else 0,core[k]+(head[k] if final else 0)))
            dues.append(due)
        root+=k
    assert root==len(words)-1
    latest=[10**22]*(len(events)+1)
    remaining=[0]*(len(events)+1)
    outputs=[0]
    for a in events:
        outputs.append(outputs[-1]+a.out)
    for i in reversed(range(len(events))):
        latest[i]=min(dues[i],latest[i+1])-events[i].ns
        remaining[i]=remaining[i+1]+events[i].ns
    return events,latest,remaining,dues,outputs


def publish_credit(previous,t,outputs,gap):
    due,queued=previous
    if queued and due<=t:
        sends=min(queued,(t-due)//gap+1)
        queued-=sends
        due+=sends*gap
    for _ in range(outputs):
        queued+=1
        if t>=due or queued>=32:
            due,queued=t+gap,queued-1
    return due,queued


def construct(offers,programs,end,core,head,fees,mode,beam,bands):
    n=len(offers)
    lengths=tuple(len(p[0]) for p in programs)
    start=min(o.release for o in offers)

    @cache
    def price(signature):
        if signature[0].kind=="prefill":
            return signature[0].ns
        d=history_fee(fees,[a.history for a in signature if a.kind=="draft"],bands)
        v=core[sum(a.width for a in signature if a.kind=="verify")]
        return (max(d,v) if mode=="overlap" else d+v) + head[sum(a.head for a in signature)]

    # Each bucket advances exactly this many per-lane instructions. Keep the earliest
    # time per progress vector, then a small beam balancing remaining work and deadlines.
    total=sum(lengths)
    buckets=[{} for _ in range(total+1)]
    initial=(0,)*n
    initial_credit=tuple((o.first_due,0) for o in offers)
    buckets[0][initial]=(start,None,None,initial_credit)
    parents={}
    peak=0
    for level in range(total+1):
        entries=buckets[level]
        if not entries:
            continue
        def slack_after(state,credit,now):
            margins=[]
            for i,(ix,limit) in enumerate(zip(state,lengths)):
                if ix==limit:
                    continue
                o,p=offers[i],programs[i]
                due,queued=credit[i]
                lost=o.first_due+p[4][ix]*o.gap-due-queued*o.gap
                margins.append(min(end-p[2][ix],p[1][ix]-lost)-now)
            return min(margins,default=end-now)
        def score(item):
            state,(now,_,_,credit)=item
            left=[p[2][ix] for p,ix in zip(programs,state)]
            slack=slack_after(state,credit,now)
            return now + max(max(left),sum(left)*.70) - .20*min(slack,2_000_000_000),now
        kept=sorted(entries.items(),key=score)[:beam]
        peak=level
        for state,(now,prev,via,credit) in kept:
            parents[state]=(prev,via)
            if state==lengths:
                actions=[]
                while parents[state][0] is not None:
                    state,step=parents[state]
                    actions.append(step)
                return list(reversed(actions)),peak
            active=[i for i in range(n) if state[i]<lengths[i]]
            arrivals=sorted({offers[i].release for i in active if offers[i].release>now})
            for begin in [now,*arrivals[:1]]:
                ready=[i for i in active if offers[i].release<=begin]
                if not ready:
                    continue
                for count in range(1,len(ready)+1):
                    for selected in combinations(ready,count):
                        step=tuple(programs[i][0][state[i]] for i in selected)
                        if count>1 and any(a.kind=="prefill" for a in step):
                            continue
                        if sum(a.width for a in step)>CAP:
                            continue
                        if mode=="split" and any(a.kind=="draft" for a in step) and any(a.kind=="verify" for a in step):
                            continue
                        finish=begin+price(step)
                        nxt=tuple(x+(i in selected) for i,x in enumerate(state))
                        if finish>end or any(finish>credit[i][0]+credit[i][1]*offers[i].gap
                                             for i in active):
                            continue
                        updated=list(credit)
                        for i,a in zip(selected,step):
                            if a.out:
                                updated[i]=publish_credit(credit[i],finish,a.out,offers[i].gap)
                        updated=tuple(updated)
                        slack=slack_after(nxt,updated,finish)
                        if slack<0:
                            continue
                        pending=buckets[level+count]
                        previous=pending.get(nxt)
                        if previous is None or finish-.2*min(slack,2_000_000_000)<(
                                previous[0]-.2*min(slack_after(nxt,previous[3],previous[0]),2_000_000_000)):
                            pending[nxt]=(finish,state,(begin,finish,selected),updated)
        buckets[level]={}
    return None,peak


def client_witness(actions,offers,programs,end):
    cursor=[0]*len(offers)
    ready=[[] for _ in offers]
    for begin,finish,selected in actions:
        for i in selected:
            a=programs[i][0][cursor[i]]
            cursor[i]+=1
            ready[i].extend([finish]*a.out)
    clients=[]
    for o,completed in zip(offers,ready,strict=True):
        sent,peak=buffered_delivery(completed,o)
        gap=max((b-a for a,b in zip(sent,sent[1:])),default=0)
        clients.append(dict(row=o.row,words=len(sent),first=sent[0],last=sent[-1],max_gap=gap,buffer=peak,
                            passed=sent[0]<=o.first_due and gap<=o.gap and sent[-1]<=end))
    return clients


def main(output,by_history):
    refs,tapes,_=read_inputs()
    panels,core,head=cohorts(refs)
    profiles=fast_prices()[0]
    fee=profiles["fastest"]
    bands=profiles if by_history else None
    prize=json.loads((OUT/"prices.json").read_bytes())
    reports={}
    for label,all_offers,end,_,pref in panels[:2]:
        by_id={o.row:o for o in all_offers}
        progs={r:program(o,refs[r],tapes[r],end,pref[r],core,head,fee,bands)
               for r,o in by_id.items() if r in tapes}
        for mode in ("split","overlap"):
            key=label+"/"+mode
            groups=prize["bounds"][key]["largest_unexcluded"]
            answers=[]
            for group in groups:
                os=[by_id[i] for i in group]
                ps=[progs[i] for i in group]
                if any(p is None for p in ps):
                    answers.append(dict(group=group,solo_impossible=True))
                    continue
                route,peak=construct(os,ps,end,core,head,fee,mode,16,bands)
                ans=dict(group=group,steps=sum(len(p[0]) for p in ps),furthest_level=peak)
                if route:
                    ans.update(actions=route,clients=client_witness(route,os,ps,end),
                               programs=[[list((v.kind,v.width,v.out,v.head)) for v in p[0]] for p in ps])
                answers.append(ans)
            reports[key]=answers
    with output.open("x") as f:
        json.dump(dict(beam=16,by_history=by_history,panels=reports,scope="Fixed per-lane hindsight paths, bounded beam. "
                       "Only a verified successful trace is a lower bound; a failed search excludes nothing."),f,
                  separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--by-history",action="store_true")
    args=p.parse_args()
    main(args.output,args.by_history)
