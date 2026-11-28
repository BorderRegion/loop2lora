"""Audit candidate availability, suffix renewals, and every issued native calendar from raw records."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elastic_arrival_envelope import MANIFEST, records
from elastic_barrier_cohorts import audit_actions
from elastic_insertion_clock import inputs
from elastic_matched_evidence import identifiers
from elastic_prefill_sources import read, write
from elastic_prefill_tariff import build
from elastic_whole_inputs import CAPACITY, full_window, outcome, prices


def lookup_windows(tokens):
    tokens=np.array(tokens)
    for width in range(min(2,len(tokens)-1),0,-1):
        windows=np.lib.stride_tricks.sliding_window_view(tokens,width)
        earlier=np.flatnonzero(np.all(windows[:-1]==windows[-1],axis=1))
        if earlier.size:
            start=int(earlier[0])+width
            words=tokens[start:start+12].tolist()
            return words[:words.index(0)] if 0 in words else words
    return []


def source_checks(report,cache):
    held=report["held"]
    spec=read(MANIFEST)
    ids=identifiers(cache,set(map(int,held)),spec) if cache else None
    counts={}
    for q in (2,3):
        by_source={s:Counter() for s in ("copy","upstream","majority","pooled")}
        qrows=[(r,c) for r,c in held.items() if c["quarter"]==q]
        for r,c in qrows:
            gold=c["known_words"]
            if ids is not None:
                for phase,chain in c["upstream"].items():
                    context=ids[int(r)]+(gold[:1] if phase=="after_first" else [])
                    assert chain==lookup_windows(context)
            first={"copy":c["lookup"]["arrival"],"upstream":c["upstream"]["arrival"],"majority":c["majority_arrival"]}
            lengths={s:sum(1 for i in range(1,min(len(d),len(gold))+1) if d[:i]==gold[:i]) for s,d in first.items()}
            lengths["pooled"]=max(lengths.values())
            for s,n in lengths.items():
                row=by_source[s]
                row["verified_first"]+=int(n>=1)
                row["verified_first_three"]+=int(n>=3)
                row["total_known_matching_positions"]+=n
        counts[q]=dict(offered=len(qrows),with_any_words=sum(bool(c["known_words"]) for _,c in qrows),
                       with_three_words=sum(len(c["known_words"])>=3 for _,c in qrows),methods=by_source)
    shallow={}
    for row,c in report["prompt_readouts"].items():
        depth=c["depth"]
        def all_paths(i,t):
            if i==len(c["words"]) or c["words"][i]==0:
                return [()]
            paths=[()]
            for k,x in enumerate(c["reads"][i],1):
                if x==c["words"][i] and t+k<depth:
                    paths.extend((depth-t-k,)+suffix for suffix in all_paths(i+1,t+k))
            return paths
        best=max(all_paths(0,0),key=lambda p:(len(p),sum(p)))
        actual=tuple(x["native_visits_before_first_word"] for x in c["earned"]["earliest_correct"])
        assert actual==best
        shallow[row]=dict(advanced=len(best),useful_native_visits=sum(best),depth=depth)
    return dict(held=counts,observed_prompt_depth_paths=shallow)


def observed_guesses(b):
    groups,values={},{}
    with gzip.open(f"evidence/207/ouro4-tail-b{b}.jsonl.gz","rt") as f:
        for line in f:
            r=json.loads(line)
            if r["kind"]=="group":
                groups[r["index"]]=r
            if r["kind"]!="arm" or not r["audit"] or not r["window"]:
                continue
            g=groups[r["group"]]
            assert not r["failures"]
            for tick in r["ticks"]:
                for slot,pos,word,guess in tick["commits"]:
                    key=(g["rows"][slot],f"{r['proposal_depth']}/{r['window']}",pos-g["lengths"][slot]+1)
                    assert key not in values
                    values[key]=(word,guess)
    return values


def renewals(report):
    one,two=(observed_guesses(b) for b in (1,2))
    assert one==two
    clients=report["clients"]
    n=report["pooled_intervals"]
    rank=(95*n+99)//100
    base=sorted(t for c in clients.values() for t in c["arms"]["1/0"]["gaps_ns"])[rank-1]
    assert base==report["cdb_p95_ns"]
    for p in report["panels"]:
        h=p["horizon"]
        menus=[]
        for r,c in clients.items():
            options=[]
            for key,arm in c["arms"].items():
                times=arm["gaps_ns"]
                if key=="1/0":
                    cut=h
                else:
                    miss=[]
                    for i in range(h+1,len(times)+1):
                        word,guess=one[int(r),key,i]
                        if guess is not None and guess!=word:
                            miss.append(i)
                    cut=next(iter(miss),len(times)) if h else 0
                options.append([0]*min(cut,len(times))+times[cut:])
            menus.append(options)
        def late(threshold):
            return sum(min(sum(t>threshold for t in schedule) for schedule in opts) for opts in menus)
        limit=p["oracle_p95_ns"]
        assert late(2*base//3)==p["minimum_late"] and late(limit)<=n-rank and late(limit-1)>n-rank
    tiny=records(Path("evidence/207/huginn16-real-b1.jsonl"))
    arms={}
    for a in tiny:
        if a["kind"]=="arm" and not a["audit"]:
            assert not a["failures"] and a["lanes"][0]["words_match"]
            events=[item for tick in a["ticks"] for item in tick["commits"]]
            arms[a["window"]]=dict(gaps_ns=[round(t*10**6) for t in a["lanes"][0]["itl_ms"]],
                                   rejected=[i for i,(_,_,word,guess) in enumerate(events,1)
                                             if guess is not None and word!=guess])
    return dict(compared_b1_b2_gold_and_guesses=len(one),all_identical=True,checked_horizons=len(report["panels"]),
                huginn16_one_request=dict(row=tiny[0]["rows"][0],arms=arms))


def case_audit(directory,q,shared):
    refs,_,core,head,_,_,observed,_=shared
    offers=full_window(q,1)
    panel=SimpleNamespace(by={o.row:o for o in offers},pref=prices(offers,observed,"paid"),
                          core=core,head=head,capacity=read(CAPACITY))
    records_by_key=defaultdict(list)
    with gzip.open(directory/f"q{q}-actions.jsonl.gz","rt") as f:
        for line in f:
            key,*action=json.loads(line)
            records_by_key[key].append(action)
    whole=read(directory/f"q{q}.json")["panels"]
    assert set(records_by_key)==set(whole)
    events=delivered=0
    for key,record in whole.items():
        _,stage,_=key.split("/")
        lengths={r:outcome(panel.by[r],refs,"cap") for r in record["order"]}
        opening={}
        for r in lengths:
            d=record["opening"][str(r)]
            n=d["verified_successors"]
            w=d["issued"]
            assert 0<=n<=w and n<lengths[r] and d["separate_ns"]==panel.by[r].depth*core[w]+head[w]
            pre=head[w+1]-head[1] if stage=="head_joint" else 0
            post=d["separate_ns"] if stage.startswith("post") else 0
            if stage=="head_after" and (n or d["observed_prefix_length"]==0):
                post=head[w]
            opening[r]=(pre,post,n)
        actions=records_by_key[key]
        result=audit_actions(panel,record["order"],lengths,actions,4,opening)
        assert json.loads(json.dumps(result))==record["clients"]
        events+=len(actions)
        delivered+=sum(lengths.values())
    cases=read(directory/f"tariff{q}.json")["panels"]
    boundaries={}
    for label,certificate in cases.items():
        if label=="all-three":
            original=records_by_key["perfect/prefill/3"]
        else:
            mode=label.removeprefix("minimum-")
            original=read(directory/f"v{q}-{mode}.json")["witness"]["actions"]
        openings={int(r):tuple(v) for r,v in certificate["earned_at_first"].items()}
        lengths={r:outcome(panel.by[r],refs,"cap") for r in openings}
        charged={r:(a+certificate["charged_ns"][str(r)],b,n) for r,(a,b,n) in openings.items()}
        clock=audit_actions(panel,list(lengths),lengths,certificate["actions"],4,charged)
        assert json.loads(json.dumps(clock))==certificate["clock"]
        graph,invoice,_=build(panel,original,lengths,openings)
        nodes={name:i for i,name in enumerate(graph.names)}
        ppm=certificate["ppm"]
        assert 0<=ppm<10**6
        # Verify each infeasible-cycle arc against full-graph forward distances
        # or an invoiced prefill. The producer contracts reverse shortest paths.
        extra={(f,s):-d-((certificate["standalone_ns"][str(r)]*(ppm+1)+999999)//1000000)
               for r,f,s,d in invoice}
        cycle=certificate["negative_cycle_at_next_ppm"]
        assert sum(v[2] for v in cycle)==certificate["negative_cycle_sum_ns"]<0
        for i,(a,b,w) in enumerate(cycle):
            assert b==cycle[(i+1)%len(cycle)][0]
            u,v=nodes[tuple(a)],nodes[tuple(b)]
            assert w in (extra.get((u,v)),graph.distances(u,[v])[v])
        boundaries[label]=dict(ppm=ppm,cycle_ns=certificate["negative_cycle_sum_ns"])
    return dict(panels=len(whole),native_events=events,client_receipts=delivered,surcharges=boundaries)


def main(directory,cache):
    shared=inputs()
    result=dict(sources=source_checks(read(directory/"sources.json"),cache),
                low_batch=renewals(read(directory/"restart.json")),
                quarters={q:case_audit(directory,q,shared) for q in (2,3)})
    write(directory/"audit.json",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--token-cache",type=Path)
    a=cli.parse_args()
    main(a.directory,a.token_cache)
