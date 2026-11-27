"""Construct causal native and one-shadow schedules inside the E217 quoted price model."""

import argparse
from collections import Counter
from dataclasses import dataclass,field
from itertools import combinations
import json
from pathlib import Path

from elastic_admission import cost
from elastic_arrival_envelope import CORE, HEAD, MANIFEST, Offer, digest, price_table, records, window


PREFILL = Path("evidence/207/ouro-prefill-deadline-bound.json")
RULE = Path("evidence/207/ouro-admission-rule.json")
PAID = Path("evidence/216/service.json")


@dataclass
class Stream:
    o: Offer
    ref: dict
    ready: list = field(default_factory=list)
    root: int = 0
    shadow: int = 0
    proposed: int | None = None
    margin: float | None = None
    last_grant: int = -1

    def next_due(self):
        return self.o.first_due+len(self.ready)*self.o.gap


def costs():
    offers,end = window()
    meta = {o["row"]:o for o in json.loads(MANIFEST.read_bytes())["requests"]}
    table = {(r["depth"],r["upper"],r["slo"]):r for p in json.loads(PREFILL.read_bytes())["panels"]
             if p["model"]=="ouro" for r in p["deadline_table"]}
    pref = {o.row:cost(meta[o.row],"ouro",table)[:2] for o in offers}
    return (offers,end,pref,price_table(json.loads(CORE.read_bytes())["price_menus_ns"]["bare_core"]),
            price_table(json.loads(HEAD.read_bytes())["head_menu_ns"]))


def load_refs(paths):
    refs = {}
    for path in paths:
        for r in records(path):
            if r["kind"] == "native":
                n = len(r["words"])
                if (len(r["reads"]) != n-1 or any(len(x)!=r["depth"] or x[-1]!=w
                        for x,w in zip(r["reads"],r["words"][1:],strict=True))):
                    raise ValueError("misaligned native suffix proposals")
                refs[r["row"]]=r
    return refs


def prefill_prices(label,estimates):
    pref={rid:v[0] if label!="free" else 0 for rid,v in estimates.items()}
    if label=="paid_guest":
        pref[14123]=json.loads(PAID.read_bytes())["guest_compute_to_first_ns"]
    return pref


def probe_depth(probe,depth):
    if probe=="half":
        return depth//2
    if probe=="late":
        return depth-1
    return probe


def run(offers,end,refs,pref,core,head,arm,probe=1,layout="all",tax=0,log=False,
        stop_on_miss=True,admit=None,prefill_tax=None):
    """The dispatcher observes only completed reads, public budgets and released arrivals."""
    pending = list(reversed(offers))
    active = []
    completed = []
    now, tick = offers[0].release, 0
    counts, widths = Counter(), Counter()
    declined=[]
    held=None
    events = [] if log else None
    while pending or active:
        if not active and pending[-1].release>now:
            now=pending[-1].release
        if pending and pending[-1].release<=now:
            o=pending.pop()
            if admit and not admit(o,active,now):
                declined.append(o.row)
                continue
            begin=now
            now+=pref[o.row]+(prefill_tax or {}).get(o.row,0)
            if not refs[o.row]["complete"]:
                raise ValueError("a censored stream cannot back a complete-request witness")
            s=Stream(o,refs[o.row],ready=[now])
            if len(s.ref["words"])>1:
                active.append(s)
            else:
                completed.append(s)
            if log:
                events.append(["prefill",o.row,begin,now])
            if stop_on_miss and now>min(end,o.first_due):
                return None
            continue
        due=min(s.next_due() for s in active)
        if layout=="urgent":
            roots=[s for s in active if s.next_due()<=due+core[len(active)]]
        elif layout=="slack":
            slacks=[s.next_due()-(s.o.depth-s.root)*core[1] for s in active]
            roots=[s for s,d in zip(active,slacks,strict=True) if d<=min(slacks)+core[len(active)]]
        else:
            roots=list(active)
        use_spec=arm!="cdb" and (not arm.startswith("binary") or len(active)<=int(arm[6:]))
        eligible=[s for s in roots if use_spec and s.proposed is not None and s.shadow<s.root]
        counts["contested_shadow_ticks"]+=int(len(eligible)>1)
        if arm=="sticky":
            children=[s for s in eligible if (s.o.row,len(s.ready))==held]
            if not children:
                children=sorted(eligible,key=lambda s:(s.last_grant,s.o.row))[:1]
            if children:
                held=(children[0].o.row,len(children[0].ready))
        elif arm=="uniform":
            children=sorted(eligible,key=lambda s:(s.last_grant,s.o.row))[:1]
        elif arm in ("deadline","margin"):
            if arm=="margin":
                # Missing margins in the two original long acquisitions receive the middle tier.
                def priority(s):
                    m=s.margin
                    tier=0 if m is None or .5<m<=2 else 1 if m>2 else -1
                    return (-tier,s.next_due(),s.last_grant,s.o.row)
            else:
                def priority(s):
                    return (s.next_due(),s.last_grant,s.o.row)
            children=sorted(eligible,key=priority)[:1]
        else:
            children=eligible
        for s in children:
            s.shadow+=1
            s.last_grant=tick
        for s in roots:
            s.root+=1
        optional=[s for s in roots if use_spec and s.proposed is None and s.root==probe_depth(probe,s.o.depth)
                  and s.root<s.o.depth and len(s.ready)+1<s.o.cap]
        terminal=[s for s in roots if s.root==s.o.depth]
        width=len(roots)+len(children)
        begin=now
        now+=core[width]+head[len(optional)+len(terminal)]+tax
        for s in optional:
            index=len(s.ready)-1
            visit=s.root-1
            s.proposed=s.ref["reads"][index][visit]
            margins=s.ref.get("margins")
            s.margin=margins[index][visit] if margins is not None else None
        if log:
            events.append(["core",begin,now,[s.o.row for s in roots],[s.o.row for s in children],
                           [s.o.row for s in optional],[s.o.row for s in terminal]])
        for s in terminal:
            actual=s.ref["words"][len(s.ready)]
            keep=s.proposed==actual and len(s.ready)+1<len(s.ref["words"])
            if keep:
                counts["accepted_shadow_cells"]+=s.shadow
            else:
                counts["discarded_shadow_cells"]+=s.shadow
            s.root=s.shadow if keep else 0
            s.shadow,s.proposed,s.margin=0,None,None
            if stop_on_miss and now>min(end,s.next_due()):
                return None
            s.ready.append(now)
            if len(s.ready)==len(s.ref["words"]):
                active.remove(s)
                completed.append(s)
        counts.update(core_ticks=1,root_cells=len(roots),shadow_cells=len(children),
                      optional_heads=len(optional),terminal_heads=len(terminal))
        widths[width]+=1
        tick+=1
        if stop_on_miss and now>end:
            return None
    clients=[]
    for s in sorted(completed,key=lambda s:s.o.row):
        # Publish each word by its public deadline. Flush any already verified queue at EOS.
        delivered=[]
        last=s.ready[-1]
        for i,t in enumerate(s.ready):
            delivery=max(t,min(s.o.first_due+i*s.o.gap,last))
            delivered.append(delivery)
        gaps=[b-a for a,b in zip(delivered,delivered[1:])]
        peak=0
        if log:
            from bisect import bisect_left
            peak=max((i+1-bisect_left(delivered,t) for i,t in enumerate(s.ready)),default=0)
        clients.append(dict(row=s.o.row,words=len(delivered),first_ns=delivered[0],last_ns=last,
                            max_gap_ns=max(gaps,default=0),max_stored_at_ready=peak,
                            passed=delivered[0]<=s.o.first_due and max(gaps,default=0)<=s.o.gap and last<=end))
    result=dict(clients=clients,declined=declined,end_ns=now,counts=dict(counts),widths=dict(sorted(widths.items())))
    if log:
        result["events"]=events
    return result


def solutions(pop,end,refs,pref,core,head,arm,probe,layout,exclusions,upper,tax=0):
    def permitted(subset):
        ids={o.row for o in subset}
        return not any(es<=ids for es in exclusions)
    # Maximize complete requests first, then use the earliest return to select a single witness.
    for count in range(min(len(pop),upper),0,-1):
        witnesses=[]
        for tail in combinations(pop[1:],count-1):
            cohort=(pop[0],*tail)
            if permitted(cohort):
                res=run(cohort,end,refs,pref,core,head,arm,probe,layout,tax)
                if res:
                    assert all(r["passed"] for r in res["clients"])
                    witnesses.append((res["end_ns"],tuple(o.row for o in cohort)))
        if witnesses:
            finish,rows=min(witnesses)
            return dict(count=count,rows=rows,end_ns=finish,successful_sets=len(witnesses))
    return dict(count=0,rows=[],end_ns=None,successful_sets=0)


def main(args):
    offers,end,estimates,core,head=costs()
    refs=load_refs(args.logs)
    pop=[o for o in offers if o.row in refs and refs[o.row]["complete"]]
    assert pop[0].row==14119
    env=json.loads(args.envelope.read_bytes())["panels"]["early"]
    dual=json.loads(args.dual.read_bytes())["panels"]
    evidence={}
    selected_witnesses={}
    online={}
    cutoff=json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    for label in ("free","dev","paid_guest"):
        pref=prefill_prices(label,estimates)
        arms={}
        for arm in ("cdb","static","binary1","binary2","binary4","uniform","sticky","deadline","margin"):
            exclusions=[set(x["rows"]) for x in env["native_1" if arm=="cdb" else "shallow_2"]["minimal_exclusions"]]
            configs=[]
            for layout in ("all","urgent","slack"):
                for probe in ((1,) if arm=="cdb" else (1,2,3,"half","late")):
                    key=("native_1" if arm=="cdb" else f"live_read{probe}_2" if isinstance(probe,int)
                         else "live_shallow_2")
                    gate=dual[label][key]
                    masks=exclusions+[set(x["rows"]) for x in gate["certificates"]]
                    s=solutions(pop,end,refs,pref,core,head,arm,probe,layout,masks,gate["max_requests"])
                    configs.append(dict(arm=arm,probe=probe,layout=layout,**s))
            best=min(configs,key=lambda c:(-c["count"],c["end_ns"] or 10**18))
            cohort=[o for o in pop if o.row in best["rows"]]
            if cohort:
                detail=run(cohort,end,refs,pref,core,head,arm,best["probe"],best["layout"],log=True)
                events=detail.pop("events")
                assert detail["end_ns"]==best["end_ns"]
                if label=="dev" and arm in ("cdb","static","deadline","margin"):
                    selected_witnesses[arm]=events
                best={**best,**detail}
            arms[arm]=dict(best=best,alternatives=configs)
        evidence[label]=arms
        # Existing development admission cutoff, depth-relative fixed probe, no future lengths or arrivals.
        online[label]=[]
        for capacity in (1,2,3):
            def admit(o,active,now):
                return len(active)<capacity and estimates[o.row][1]<=cutoff and now+pref[o.row]<=o.first_due
            for arm in ("cdb","static","binary2","uniform","sticky","deadline","margin"):
                for probe in (("half",) if arm=="cdb" else ("half",2)):
                    trial=run(offers,end,refs,pref,core,head,arm,probe,"all",admit=admit,stop_on_miss=False)
                    online[label].append(dict(capacity=capacity,arm=arm,probe=probe,declined=trial["declined"],
                                              end_ns=trial["end_ns"],meets_handback=trial["end_ns"]<=end,
                                              clients=trial["clients"]))
    return dict(sources={str(p):digest(p) for p in [args.envelope,args.dual,PREFILL,RULE,PAID,CORE,HEAD,*args.logs]},
                complete_rows=[o.row for o in pop],handoff_ns=end,panels=evidence,
                dev_tick_witnesses=selected_witnesses,development_admission=online,
                scope="All twelve in denominator. The enumerated policies choose admission sets ex post. "
                      "The separate online policies see only released offers, their development price and observed "
                      "progress. A shadow is first probed after its input is verified. All results use width "
                      "prices, output buffering, and the specified separate prefill charge.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("envelope",type=Path)
    p.add_argument("dual",type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    a=p.parse_args()
    res=main(a)
    a.output.write_text(json.dumps(res,separators=(",",":"),allow_nan=False)+"\n")
    for label,arms in res["panels"].items():
        print(label,[(k,v["best"]["count"],v["best"]["rows"]) for k,v in arms.items()])
