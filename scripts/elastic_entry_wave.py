"""Replay causal two-position mixed waves with corpus entries, shallow corrections and rollback."""

import argparse
from collections import Counter,deque
from dataclasses import dataclass
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_arrival_schedule import RULE, Stream, costs, prefill_prices
from elastic_entry_sources import load


@dataclass
class Live(Stream):
    seeded: bool=False
    previous_read: int | None=None


def buffered_delivery(ready,offer,capacity=32):
    """Publish on an existing client deadline, a full queue, or native EOS/cap."""
    pending=deque()
    delivered=[]
    due=offer.first_due
    peak=0
    def send(t):
        nonlocal due
        assert pending.popleft()<=t
        delivered.append(t)
        due=t+offer.gap
    for t in ready:
        while pending and due<=t:
            send(due)
        pending.append(t)
        peak=max(peak,len(pending))
        if t>=due or len(pending)>=capacity:
            send(t)
    while pending:
        send(ready[-1])
    assert len(delivered)==len(ready) and peak<=capacity
    return delivered,peak


def choose(event,src):
    if src=="none":
        return None
    if src=="copy":
        return event["recent_id"]
    if src=="table":
        return event["dict_id"]
    if src=="copy_table":
        return event["recent_id"] if event["recent_id"] is not None else event["dict_id"]
    if src in ("qualified","blind"):
        return event["qualified_id"]
    if src=="paid_table":
        donor=event["readout"]
        return donor["paid_draw"] if donor and donor["paid_draw"] is not None else event["dict_id"]
    raise ValueError(src)


def qualify(events,refs,tokens):
    for rid,ev in events.items():
        past=tokens[str(rid)]["ouro"][:]
        pairs=set(zip(past[:-2],past[1:-1]))
        for e,key in zip(ev,refs[rid]["words"][:-1],strict=True):
            if len(past)>=2:
                pairs.add((past[-2],past[-1]))
            copy=e["recent_id"]
            e["qualified_id"]=copy if (past[-1],key) in pairs or copy==e["dict_id"] else None
            past.append(key)


def replay(offers,end,refs,events,pref,core,head,source,arm,layout,probe,on_conflict,
           admission=None,lookup_ns=0,log=False):
    pending=list(reversed(offers))
    active,done,declined,actions=[],[],[],[]
    now,tick=offers[0].release,0
    counts=Counter()
    while active or pending:
        if not active:
            now=max(now,pending[-1].release)
        if pending and pending[-1].release<=now:
            o=pending.pop()
            if admission and not admission(o,active,now):
                declined.append(o.row)
                continue
            ref=refs[o.row]
            if not ref["complete"]:
                raise ValueError("need an uncensored native stream to dispatch")
            begin=now
            now+=pref[o.row]
            s=Live(o,ref,ready=[now])
            (done if len(ref["words"])==1 else active).append(s)
            if log:
                actions.append(dict(kind="prefill",row=o.row,begin=begin,end=now))
            continue
        if layout=="all":
            roots=active[:]
        else:
            urgency={s.o.row:s.next_due()-(s.o.depth-s.root)*core[1]*(layout=="slack") for s in active}
            cutoff=min(urgency.values())+core[len(active)]
            roots=[s for s in active if urgency[s.o.row]<=cutoff]
        enabled=arm!="native" and (arm!="binary" or len(active)<=2)
        begin=now
        for s in roots:
            if enabled and not s.seeded and s.proposed is None and len(s.ready)+1<s.o.cap and source!="none":
                # Only the already verified root is looked up. A donor on a wrong branch
                # is never used to decide how to schedule its descendants.
                s.proposed=choose(events[s.o.row][len(s.ready)-1],source)
                s.seeded=True
                counts["source_queries"]+=1
                now+=lookup_ns
        children=[s for s in roots if enabled and s.proposed is not None and s.shadow<=s.root]
        if arm=="uniform":
            children=sorted(children,key=lambda s:(s.last_grant,s.o.row))[:1]
        elif arm=="deadline":
            children=sorted(children,key=lambda s:(s.next_due(),s.last_grant,s.o.row))[:1]
        elif arm not in ("static","binary","native"):
            raise ValueError(arm)
        for s in children:
            s.shadow+=1
            s.last_grant=tick
        for s in roots:
            s.root+=1
        qualified=source in ("qualified","blind")
        def needs_read(s):
            if qualified:
                return s.root in (1,s.o.depth//2)
            return probe and s.root==probe and (s.proposed is None or on_conflict=="replace")
        front=[s for s in roots if enabled and s.root<s.o.depth and len(s.ready)+1<s.o.cap and needs_read(s)]
        terminal=[s for s in roots if s.root==s.o.depth]
        extra=[s for s in children if s.shadow==s.o.depth]
        assert all(s in terminal for s in extra)
        now+=core[len(roots)+len(children)]+head[len(front)+len(terminal)+len(extra)]
        counts.update(ticks=1,core_cells=len(roots)+len(children),shallow_heads=len(front),
                      terminal_heads=len(terminal)+len(extra),shadow_cells=len(children))
        for s in front:
            pick=s.ref["reads"][len(s.ready)-1][s.root-1]
            if source=="qualified":
                margins=s.ref.get("margins")
                m=margins[len(s.ready)-1][s.root-1] if margins is not None else None
                agree=pick in (s.proposed,s.previous_read)
                s.previous_read=pick
                if (m is not None and m<=.5) or ((m is None or m<=2) and not agree):
                    pick=None
            if s.proposed is not None and s.proposed!=pick:
                counts["shallow_replacements"]+=1
                counts["discarded_cells"]+=s.shadow
                s.shadow=0
            s.proposed=pick
        emitted=[]
        for s in terminal:
            words=s.ref["words"]
            gold=words[len(s.ready)]
            s.ready.append(now)
            checked=s.proposed is not None and s.proposed==gold and len(s.ready)<len(words)
            if checked:
                counts["accepted_cells"]+=s.shadow
                s.root=s.shadow
                if s.root==s.o.depth:
                    # Only this branch can use the second terminal read. A full read was
                    # also paid on every wrong or post-EOS child advancing to this visit.
                    s.ready.append(now)
                    s.root=0
                    counts["double_commits"]+=1
            else:
                counts["discarded_cells"]+=s.shadow
                s.root=0
            emitted.append((s.o.row,len(s.ready)))
            s.proposed,s.shadow,s.seeded,s.previous_read=None,0,False,None
            if len(s.ready)==len(words):
                done.append(s)
                active.remove(s)
        if log:
            actions.append(dict(kind="core",begin=begin,end=now,roots=[s.o.row for s in roots],
                                children=[s.o.row for s in children],probes=[s.o.row for s in front],
                                terminals=[s.o.row for s in terminal],child_heads=[s.o.row for s in extra],
                                emitted=emitted))
        tick+=1
    clients=[]
    for s in done:
        last=s.ready[-1]
        emit,peak=buffered_delivery(s.ready,s.o)
        gap=max((b-a for a,b in zip(emit,emit[1:])),default=0)
        excess=max(t-min(end,s.o.first_due+i*s.o.gap) for i,t in enumerate(s.ready))
        passed=emit[0]<=s.o.first_due and gap<=s.o.gap and last<=end
        assert not passed or excess<=0
        detail=dict(row=s.o.row,words=len(emit),max_gap_ns=gap,first_ns=emit[0],last_ns=last,
                    passed=passed,peak_buffer=peak,excess_ns=excess)
        if log:
            detail.update(ready=s.ready,delivered=emit)
        clients.append(detail)
    result=dict(clients=sorted(clients,key=lambda c:c["row"]),declined=declined,end_ns=now,
                missed_by_ns=max(c["excess_ns"] for c in clients),met=sum(c["passed"] for c in clients),
                counts=dict(counts))
    if log:
        result["actions"]=actions
    return result


def main(args):
    data=json.loads(args.bounds.read_bytes())
    events={int(k):v for k,v in data["events"].items()}
    refs,tokens,_=load()
    qualify(events,refs,tokens)
    offers,end,estimates,core,head=costs()
    cutoff=json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    table=json.loads(args.corpus.read_bytes())["two_then_one_lookup"]
    lookup=(max(table["total_ns"])+table["queries_per_repeat"]-1)//table["queries_per_repeat"]
    proposals=("none","copy","table","copy_table","qualified","blind","paid_table")
    targets={}
    online={}
    for label in ("dev","paid_guest"):
        pref=prefill_prices(label,estimates)
        groups=[g["rows"] for g in data["panels"][label]["unlimited_dictionary"]["groups"]]
        cohort_results=[]
        for group in groups:
            cohort=[o for o in offers if o.row in group]
            policies=[]
            for src in proposals:
                best=None
                for arm in ("static","binary","uniform","deadline"):
                    for layout in ("all","urgent","slack"):
                        settings=((0,"wait"),) if src in ("qualified","blind") else (
                            (0,"wait"),(1,"wait"),(2,"wait"),(1,"replace"),(2,"replace"))
                        for probe,correct in settings:
                            res=replay(cohort,end,refs,events,pref,core,head,src,arm,layout,probe,correct)
                            key=(-res["met"],res["missed_by_ns"],res["end_ns"])
                            if best is None or key<best[0]:
                                best=(key,(src,arm,layout,probe,correct))
                detail=replay(cohort,end,refs,events,pref,core,head,*best[1])
                policies.append(dict(config=best[1],**detail))
            cohort_results.append(dict(group=group,best_per_source=policies))
        targets[label]=cohort_results
        online[label]=[]
        for capacity in (2,3):
            def admit(o,active,now):
                return len(active)<capacity and estimates[o.row][1]<=cutoff and now+pref[o.row]<=o.first_due
            # Native donor observation was restricted to two holdout streams. The fully
            # online corpus/copy policies have a defined source for all twelve offers.
            for src,arm in ((s,a) for s in proposals[:-1] for a in ("static","binary","uniform","deadline")):
                cfg=(src,arm,"all",2,"wait")
                res=replay(offers,end,refs,events,pref,core,head,*cfg,admission=admit,
                           lookup_ns=lookup if src in ("table","copy_table","qualified","blind") else 0,log=True)
                # Keep a trace of the four-request outcomes and the ordinary causal comparator.
                if res["met"]<4 and (capacity,src,arm)!=(3,"none","deadline"):
                    res.pop("actions")
                    for c in res["clients"]:
                        c.pop("ready");c.pop("delivered")
                online[label].append(dict(capacity=capacity,config=cfg,**res))
    out=dict(sources={str(p):digest(p) for p in (args.bounds,args.corpus,RULE)},
             hindsight_sets=targets,online=online,lookup_ns=lookup,handback_ns=end,
             scope="Causal proposals on verified roots; every dispatched real/candidate Core cell and every "
                   "read is charged. Paid-table fallback outside the two acquired rows is a partial-cohort "
                   "diagnostic only. Replays use the E217 width price menu, not a device service clock.")
    args.output.write_text(json.dumps(out,separators=(",",":"))+"\n")
    for l,r in targets.items():
        print(l,[(g["group"],[(x["config"][0],x["met"],round(x["missed_by_ns"]/1e6)) for x in g["best_per_source"]]) for g in r])
    print("best online within handback",{l:max(x["met"] for x in r if x["end_ns"]<=end) for l,r in online.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("bounds","corpus","output"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
