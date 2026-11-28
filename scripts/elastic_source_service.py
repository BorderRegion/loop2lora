"""Replay source selection with the individual request's released work and verified publication credit."""

import argparse
from dataclasses import dataclass
from functools import cache
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import CORE, HEAD, MANIFEST, digest
from elastic_arrival_schedule import PAID, PREFILL, RULE
from elastic_entry_sources import LOGS
from elastic_entry_wave import buffered_delivery
from elastic_role_prices import INDEX, MERGED
from elastic_role_witness import publish_credit
from elastic_source_program import MODES, PACKET, compile_program, data, fee


@dataclass
class Request:
    offer: object
    ready: list
    credit: tuple
    trace: tuple = ()
    ip: int = 0
    turn: int = -1
    source_decisions: int = 0

    def deadline(self):
        due, queued = self.credit
        return due + queued*self.offer.gap


def next_cost(op, depth, core, head):
    kind,w,heads,_,_,level = op
    if kind == "draft":
        return depth*core[1]+head[1]
    remaining = depth-level
    if not remaining:
        return 0
    return remaining*core[w if kind == "block" else 1]+head[w if kind == "block" else 1]


def charge(ops, core, head, profiles, band, overlap=True):
    drafts = [history for kind,_,_,history,_,_ in ops if kind == "draft"]
    width = sum(w for kind,w,_,_,_,_ in ops if kind != "draft")
    assert width + PACKET*len(drafts) <= 64
    d, v = fee(profiles, drafts, band), core[width]
    return (max(d,v) if overlap else d+v) + head[sum(a[2] for a in ops)]


def select(live, now, policy, core, head, profiles, band):
    ops = [s.trace[s.ip].public() for s in live]
    normal = [charge([op], core, head, profiles, band) for op in ops]
    rest = [next_cost(op, s.offer.depth, core, head) for s,op in zip(live,ops,strict=True)]
    if policy.startswith("uniform"):
        # Rotating first claim, then all legal same-role work (both roles under ideal overlap).
        first = min(range(len(live)),key=lambda i:(live[i].turn,live[i].offer.row))
        selected = tuple(i for i in range(len(live)) if policy.endswith("mix") or
                         (ops[i][0] == "draft") == (ops[first][0] == "draft"))
        return selected, charge([ops[i] for i in selected],core,head,profiles,band)
    best = None
    for count in range(1,len(live)+1):
        for selected in combinations(range(len(live)),count):
            work = [ops[i] for i in selected]
            if sum(op[1] for op in work)>64:
                continue
            if policy=="split" and 0<sum(op[0]=="draft" for op in work)<len(work):
                continue
            t = charge(work,core,head,profiles,band)
            late = max(now+t+rest[i]+(normal[i] if i not in selected else 0)-s.deadline()
                       for i,s in enumerate(live))
            # No width, token or acceptance from an unexecuted read is available.
            key = (max(0,late), -sum(normal[i] for i in selected)/t,
                   min(live[i].deadline() for i in selected), t)
            if best is None or key<best[0]:
                best = key,selected,t
    return best[1:]


def run(offers,end,estimate,pref,cutoff,refs,plans,mode,backend,price_visible,core,head,profiles,band,
        original=True,assignment=None):
    live, waiting, done = [],[],[]
    actions, refusals, missed = [],{},{}
    now,arrival = offers[0].release,0
    def populate(s):
        if s.ip<len(s.trace):
            return
        start=len(s.ready)-1
        local=mode if assignment is None else assignment[s.offer.row]
        binary=local.startswith("binary")
        if binary:
            local = "mask" if len(live)<=int(local[6:]) else "native"
        s.trace=plans(s.offer.row,local,start,binary)
        s.ip=0
        assert s.trace and s.trace[0].index==start
        s.source_decisions+=1
    while live or arrival<len(offers) or waiting:
        if not live and not waiting:
            now=max(now,offers[arrival].release)
        while arrival<len(offers) and offers[arrival].release<=now:
            waiting.append(offers[arrival])
            arrival+=1
        for s in live[:]:
            if now>s.deadline():
                missed[s.offer.row]="known_itl_miss"
                live.remove(s)
                done.append(s)
        for s in live:
            populate(s)
        admitted=False
        for o in waiting[:]:
            r=o.row
            predicted = pref[r] if price_visible else estimate[r][0]
            if assignment is not None and r not in assignment:
                reason="cohort_control"
            elif now+predicted>o.first_due:
                reason="first_deadline"
            elif assignment is None and estimate[r][1]>cutoff and (original or live):
                reason="development_work"
            else:
                reason=None
            if reason:
                refusals[r]=reason
                waiting.remove(o)
                continue
            if len(live)>=3:
                continue
            protected=True
            for s in live:
                op=s.trace[s.ip].public()
                remaining=charge([op],core,head,profiles,band)+next_cost(op,s.offer.depth,core,head)
                if now+predicted+remaining>s.deadline():
                    protected=False
                    break
            if not protected:
                continue
            assert refs[r]["complete"]
            begin,now=now,now+pref[r]
            credit=publish_credit((o.first_due,0),now,1,o.gap)
            s=Request(o,[now],credit)
            waiting.remove(o)
            actions.append(["prefill",r,begin,now])
            if now>o.first_due:
                missed[r]="observed_ttft_miss"
                done.append(s)
            elif refs[r]["words"][0]==0 or o.cap==1:
                done.append(s)
            else:
                live.append(s)
            admitted=True
            break
        if admitted or not live:
            continue
        chosen,t=select(live,now,backend,core,head,profiles,band)
        begin,now=now,now+t
        for s in live:
            if now>s.deadline():
                missed[s.offer.row]="observed_itl_miss"
        entries=[]
        for idx in chosen:
            s=live[idx]
            a=s.trace[s.ip]
            s.ip+=1
            s.turn=len(actions)
            r=s.offer.row
            # Reveal the actual output only after the dispatch has finished.
            entries.append([r, *a.public(), a.child, int(a.read), int(a.read_child), a.emitted])
            if a.emitted:
                s.credit=publish_credit(s.credit,now,a.emitted,s.offer.gap)
                s.ready.extend([now]*a.emitted)
        actions.append(["tick",begin,now,entries])
        for s in live[:]:
            gold=refs[s.offer.row]["words"]
            ended=len(s.ready)==s.offer.cap or gold[len(s.ready)-1]==0
            if ended or s.offer.row in missed:
                assert not ended or len(s.ready)==len(gold)
                live.remove(s)
                done.append(s)
    clients=[]
    for s in sorted(done,key=lambda s:s.offer.row):
        o=s.offer
        sent,peak=buffered_delivery(s.ready,o,32)
        gap=max((v-u for u,v in zip(sent,sent[1:])),default=0)
        complete=len(sent)==len(refs[o.row]["words"])
        passed=complete and sent[0]<=o.first_due and gap<=o.gap and sent[-1]<=end and o.row not in missed
        clients.append(dict(row=o.row,words=len(sent),complete=complete,first=sent[0],last=sent[-1],
                            max_gap=gap,peak=peak,passed=passed,source_decisions=s.source_decisions))
    passes=[c["row"] for c in clients if c["passed"]]
    assert len(clients)+len(refusals)==len(offers)
    return dict(passed=passes,count=len(passes) if not original or offers[0].row in passes else 0,
                refused=refusals,failed=missed,clients=clients,actions=actions)


def factory(offers,refs,tapes,shallow,core,head,profiles,band):
    os={o.row:o for o in offers}
    @cache
    def plans(r,mode,start=0,one_block=False):
        return compile_program(os[r],refs[r],tapes[r],shallow.get(r),mode,core,head,profiles,band,start,one_block)
    return plans


def main(output):
    refs,tapes,shallow,panels,core,head,profiles,cutoff=data()
    sources={str(p):digest(p) for p in (INDEX,MERGED,MANIFEST,CORE,HEAD,PREFILL,PAID,RULE,*LOGS)}
    all_results={}
    log=output.with_name(output.stem+"-actions.jsonl")
    with log.open("x") as logs:
        for label,pop,end,est,pref in panels:
            main_window=label.startswith("handback")
            if not main_window:
                pop=[o for o in pop if o.row in shallow and refs[o.row]["complete"]]
            if not pop:
                all_results[label]=dict(offered=[],coverage="no archived shallow trajectory",arms={})
                continue
            arms={}
            for band in ("flat","measured","2048_tail"):
                plans=factory(pop,refs,tapes,shallow,core,head,profiles,band)
                for mode in (*MODES,"binary1","binary2"):
                    for backend in ("split","mix","uniform_split","uniform_mix"):
                        for visible in ((False,True) if label=="handback_paid_guest" else (False,)):
                            if mode.startswith("binary") and backend.startswith("uniform"):
                                continue
                            arm=f"{band}/{mode}/{backend}/"+("known" if visible else "dev")
                            result=run(pop,end,est,pref,cutoff,refs,plans,mode,backend,visible,core,head,profiles,
                                       band,main_window)
                            actions=result.pop("actions")
                            ticks=[t for t in actions if t[0]=="tick"]
                            result["ticks"]=len(ticks)
                            result["packets"]=sum(a[1]=="draft" for t in ticks for a in t[3])
                            result["joint"]=sum(0<sum(a[1]=="draft" for a in t[3])<len(t[3]) for t in ticks)
                            arms[arm]=result
                            if band=="2048_tail" and not visible and mode in ("mask","slo_carry","feedback_carry","shallow_carry") and backend in ("split","mix"):
                                logs.write(json.dumps(dict(panel=label,arm=arm,actions=actions),separators=(",",":"))+"\n")
            all_results[label]=dict(offered=[o.row for o in pop],arms=arms)
    with output.open("x") as f:
        json.dump(dict(sources=sources,panels=all_results,scope="CPU replay with measured proxy prices. "
                       "No policy sees a future arrival, output count, unbought confidence, or the handback. "
                       "Known-price controls are explicitly separate."), f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
