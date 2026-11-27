"""Bound the earliest true input when a causal history source can seed the next Core row."""

import argparse
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_dual import check, epochs, separator
from elastic_arrival_envelope import MANIFEST, digest, records
from elastic_arrival_schedule import costs, load_refs, prefill_prices
from elastic_copy_frontier import copied


PREVIOUS = Path("evidence/217")
ROOT = Path("evidence/218")
LOGS = [PREVIOUS / (n+".jsonl") for n in ("long","snapshot","frontier","eight")]
PARENT = PREVIOUS / "dual.json"
TOKENS = Path("scratch/207-inputs/request-token-ids.json")


def load():
    meta=json.loads(MANIFEST.read_bytes())
    if digest(TOKENS)!=meta["token_cache_sha256"]:
        raise ValueError("changed prompt cache")
    return load_refs(LOGS),json.loads(TOKENS.read_bytes()),meta


def snapshot_sources(refs,tokens,meta):
    calibration={}
    for r in meta["requests"]:
        if r["split"]=="development":
            prompt=tokens[str(r["row"])]["ouro"]
            for key,word in zip(prompt,prompt[1:]):
                calibration.setdefault(key,set()).add(word)
    result={}
    for rid,r in refs.items():
        history=list(tokens[str(rid)]["ouro"])
        edges={}
        for key,word in zip(history,history[1:]):
            edges.setdefault(key,set()).add(word)
        keys=set(history[:-1])
        paid={history[-1]}
        inventory=set(history)
        events=[]
        for i,(key,target) in enumerate(zip(r["words"],r["words"][1:])):
            edges.setdefault(history[-1],set()).add(key)
            history.append(key)
            inventory.add(key)
            recent=copied(history,1)
            edge=target in edges.get(key,set())
            events.append(dict(actual=target,shallow=r["reads"][i].index(target)+1,
                               recent_id=recent[0] if recent else None,
                               recent=recent==[target],edge=edge,inventory=target in inventory,
                               paid_key=edge or key in paid,all_key=edge or key in paid or key in keys,
                               dev_edge=edge or target in calibration.get(key,set())))
            paid.add(key)
        result[rid]=events
    return result


def entry_span(steps,depth):
    # steps[i] is the delay from admitting input i to learning the following input.
    if not steps:
        return 0
    prev=now=0
    for i,d in enumerate(steps[:-1]):
        nxt=max(now+d,prev+depth if i else 0)
        prev,now=now,nxt
    return now+depth


def obligations(offers,end,events,source,prices,gifts=()):
    req=[]
    for o in offers:
        ev=events[o.row]
        steps=[0 if o.row in gifts or a.get(source,False) else a["shallow"] for a in ev]
        req.append(dict(row=o.row,release=o.release,first=o.first_due,due=min(end,o.first_due+len(ev)*o.gap),
                        work=o.depth*len(ev),span=entry_span(steps,o.depth),prefill=prices[o.row]))
    return req


def evaluate_groups(offers,end,events,source,pref,core,groups,gifts=()):
    req=obligations(offers,end,events,source,pref,gifts)
    outcomes=[]
    for group in groups:
        rows=[r for r in req if r["row"] in group]
        certificate=separator(rows,2,core)
        if certificate:
            demand,supply=check(rows,epochs(rows),2,core,certificate["weights"])
            assert demand>supply
        outcomes.append(dict(rows=group,span={r["row"]:r["span"] for r in rows},certificate=certificate))
    return outcomes


def source_bounds(offers,end,events,names,es,core):
    parent=json.loads(PARENT.read_bytes())["panels"]
    panels={}
    for label in ("free","dev","paid_guest"):
        pref=prefill_prices(label,es)
        base=parent[label]["live_given_2"]
        panel={}
        for name in names:
            groups=evaluate_groups(offers,end,events,name,pref,core,base["maximum_candidate_sets"])
            panel[name]=dict(upper=base["max_requests"]-int(all(g["certificate"] for g in groups)),groups=groups)
        panels[label]=panel
    return panels


def smallest_gifts(offers,end,events,pref,core,groups,source):
    summaries=[]
    for g in groups:
        surviving=[]
        rejected=[]
        for n in range(len(g)+1):
            for gifts in combinations(g,n):
                if any(set(saved)<=set(gifts) for saved in surviving):
                    continue
                item=evaluate_groups(offers,end,events,source,pref,core,[g],gifts)[0]
                if item["certificate"]:
                    rejected.append(dict(gifts=gifts,certificate=item["certificate"]))
                else:
                    surviving.append(gifts)
        summaries.append(dict(group=g,minimal_unexcluded=surviving,excluded=rejected))
    return summaries


def output_base(events,panels,gifts,paths):
    return dict(sources={str(p):digest(p) for p in [MANIFEST,TOKENS,PARENT,*LOGS,*paths]},
                horizon=2,events=events,panels=panels,minimal_unexcluded_gifts=gifts,
                scope="Same twelve arrivals and handback as E217. Every early source is combined with the "
                      "earliest correct shallow read. A surviving cohort is an upper-bound possibility.")


def preflight(output):
    offers,end,es,core,_=costs()
    refs,tokens,meta=load()
    events=snapshot_sources(refs,tokens,meta)
    names=("recent","edge","inventory","paid_key","all_key","dev_edge")
    panels=source_bounds(offers,end,events,names,es,core)
    groups=[r["rows"] for r in panels["dev"]["edge"]["groups"]]
    gifts=smallest_gifts(offers,end,events,prefill_prices("dev",es),core,groups,"edge")
    result=output_base(events,panels,gifts,[])
    output.write_text(json.dumps(result,separators=(",",":"))+"\n")
    print({l:{s:t["upper"] for s,t in p.items()} for l,p in panels.items()})
    print([g["minimal_unexcluded"] for g in gifts])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    preflight(p.parse_args().output)
