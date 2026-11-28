"""Evaluate a development-only ordinary rule and distinguish a new client from substituting incumbents."""
import argparse
from copy import copy
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest
from elastic_arrival_schedule import RULE
from elastic_insertion_clock import Panel, inputs
from elastic_insertion_cohorts import Groups
from elastic_insertion_reorder import prefill_orders, witness
from elastic_stopping_cases import partition
from elastic_whole_inputs import CAPACITY, event_writer, full_window, prices
from elastic_whole_reserve import run


def score(o,core,head):
    return o.announced_work*(o.depth*core[1]+head[1])//o.gap


def weighted(offers,core,head,kind):
    return [replace(o,announced_work=score(o,core,head)) for o in offers] if kind=="weighted" else offers


def development(shared):
    _,_,core,head,_,_,_,_=shared
    cap=json.loads(CAPACITY.read_bytes())
    cutoff=json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    dev=[full_window(q,1) for q in (0,1)]
    values=sorted(score(o,core,head) for os in dev for o in os)
    menu=[("work",cutoff),("work",10**22)]+[("weighted",values[(len(values)-1)*j//4]) for j in (1,2,3)]
    records=[]
    for kind,lim in menu:
        counts=[]
        for os in dev:
            ps=prices(os,{},"dev")
            x=run(weighted(os,core,head,kind),{o.row:o.cap for o in os},ps,core,head,"reserve_dev",cap,lim)
            counts.append(x["passed"])
        records.append(dict(kind=kind,cutoff=lim,passed=counts))
    best=max(records,key=lambda d:(sum(map(len,d["passed"])),d["kind"]=="work",min(map(len,d["passed"])),d["cutoff"]))
    return records,best


def probe(offers,price,kind,lim,panel,background):
    work=weighted(offers,panel.core,panel.head,kind)
    rec=run(work,{o.row:o.cap for o in offers},price,panel.core,panel.head,"reserve_dev",panel.capacity,lim,
            background_after_miss=background)
    proof=partition(work,panel.refs,price,panel.core,panel.head,"reserve_dev",panel.capacity,lim,False,
                    background_after_miss=background)
    ms={r["row"]:r for r in json.loads(MANIFEST.read_bytes())["requests"]}
    groups={}
    for field in ("slo","mode","ouro_depth"):
        for o in offers:
            label=f"{field}/{ms[o.row][field]}"
            g=groups.setdefault(label,[0,0])
            g[0]+=int(o.row in rec["passed"])
            g[1]+=1
    return dict(cap_passed=rec["passed"],cap_clients=rec["clients"],cap_drain=rec["drain_ns"],cap_groups=groups,
                exhaustive=proof["exhaustive"],compatible=[v["passed"] for v in proof["compatible_examples"]],
                boxes=proof["nodes"],pending=proof["pending"])


def proposed_sets(panel,k,previous,order):
    by=panel.by
    possible=[r for r in order if by[r].release+panel.pref[r]<=by[r].first_due]
    seen=set()
    def add(g):
        ids=tuple(sorted(set(g)))
        if len(ids)==k and ids not in seen:
            seen.add(ids)
            return ids
        return None
    # First keep each of the existing customers, then replace at most one.
    rest=[r for r in possible if r not in previous]
    retained=tuple(sorted(previous))
    for keep in (len(retained),len(retained)-1):
        if keep<0 or k-keep>3:
            continue
        for base in combinations(retained,keep):
            for extra in combinations(rest[:12],k-keep):
                ids=add(base+extra)
                if ids:
                    yield ids
    # Cheap whole-window alternative. Limit the number of feasible group trials,
    # not the number of arrival records or the budgets charged to these customers.
    for ids in combinations(possible[:16],k):
        group=add(ids)
        if group:
            yield group


def change_customers(panel,lib,log):
    p=copy(panel)
    p.admitted=p.protected.copy()  # New admission decisions over all offers, including old failures.
    groups=Groups(p,lib,True)
    rank=sorted(p.by,key=lambda r:(score(p.by[r],p.core,p.head),r))
    previous=set(p.protected)
    summaries={}
    for k in range(len(previous)+1,9):
        candidates=proposed_sets(p,k,previous,rank)
        tested=[]
        solution=None
        for g in candidates:
            if not next(prefill_orders(set(g),p.by,p.pref),None):
                continue
            tested.append(g)
            lengths={r:p.by[r].cap for r in g}
            solution=witness(p,set(g),lengths,True)
            if solution or len(tested)>=180:
                break
        if not solution:
            for g in tested[:32]:
                solution,_=groups.find(set(g),{r:p.by[r].cap for r in g})
                if solution:
                    break
        if not solution:
            summaries[k]=dict(tested=len(tested),found=False)
            break
        report,actions=solution
        assert set(report["clients"])==set(g) and all(c["passed"] for c in report["clients"].values())
        summaries[k]=dict(tested=len(tested),found=True,selected=g,**report)
        log.write(json.dumps([p.name,k,g,actions],separators=(",",":"))+"\n")
        previous=set(g)
    return summaries


def main(lib,orders,output):
    shared=inputs()
    dev,chosen=development(shared)
    online={}
    global_sets={}
    with event_writer(output.with_name("substitute-actions.jsonl.gz")) as log:
        for name in ("q2/history","q3/history","q3/fresh"):
            p=Panel(name,shared)
            for bg in (False,True):
                online[name+("/background" if bg else "/foreground")]=probe(
                    p.offers,p.pref,chosen["kind"],chosen["cutoff"],p,bg)
            global_sets[name]=change_customers(p,lib,log)
    with output.open("x") as f:
        json.dump(dict(source=digest(orders),development=dev,chosen=chosen,online=online,substitution=global_sets,
                       scope="The development winner is fixed across all held-out offers. Separate curated "
                             "whole-window native witnesses may change admission, see future prices and wait. "
                             "They pay the full public output cap even when the true EOS is earlier."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("lib","orders","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.lib,args.orders,args.output)
