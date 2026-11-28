"""Price the identical greedy suffix after a warmed single-request wavefront loses its last branch."""
from bisect import bisect_right
import argparse
import gzip
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest
from elastic_prefill_sources import read, write
from elastic_whole_inputs import full_window


RAW=Path("evidence/207/ouro4-tail-b1.jsonl.gz")


def nearest(values):
    return sorted(values)[(95*len(values)+99)//100-1]


def residual(row, horizon):
    gaps=row["gaps_ns"]
    if horizon==0:
        return list(gaps),0
    if row["window"]:
        skip=next((i for i in row["resets_after_successors"] if i>horizon),len(gaps))
    else:
        skip=min(horizon,len(gaps))
    return [0]*skip+gaps[skip:],skip


def all_within(gaps, limit):
    # First published at time zero. No more than 31 successors in this panel.
    # If each i-th value is ready by i*limit, a backward sweep can also flush
    # the last value at its original readiness without violating any gap.
    now=0
    ready=[0]
    for g in gaps:
        now+=g
        ready.append(now)
    feasible=all(t<=i*limit for i,t in enumerate(ready))
    paced=ready.copy()
    for j in range(len(paced)-2,-1,-1):
        paced[j]=max(paced[j],paced[j+1]-limit)
    assert (paced[0]==0)==feasible
    return feasible


def best_pooled(menus, n):
    # For a fixed threshold, requests choose independently. This avoids
    # enumerating every product of static policies across the 12 requests.
    rank=(95*n+99)//100
    options=sorted({v for choices in menus.values() for arr in choices.values() for v in arr})
    alternatives={r:{k:sorted(gaps) for k,gaps in arms.items()} for r,arms in menus.items()}
    lo,hi=0,len(options)-1
    while lo<hi:
        mid=(lo+hi)//2
        count=sum(max(bisect_right(a,options[mid]) for a in arms.values()) for arms in alternatives.values())
        if count>=rank:
            hi=mid
        else:
            lo=mid+1
    return options[lo]


def main(output):
    with gzip.open(RAW,"rt") as f:
        records=list(map(json.loads,f))
    assert records[0]["concurrency"]==1 and records[0]["mode"]=="greedy" and records[-1]["kind"]=="complete"
    assert records[0]["manifest_sha256"]==digest(MANIFEST)
    groups={}
    for record in records:
        if record["kind"]=="group":
            groups[record["index"]]=dict(meta=record,arms={})
        if record["kind"]=="arm":
            assert not record["failures"] and record["lanes"][0]["words_match"]
            groups[record["group"]]["arms"][record["proposal_depth"],record["window"],record["audit"]]=record
    contracts={o.row:o.gap for q in (0,1) for o in full_window(q,1)}
    clients={}
    for group in groups.values():
        meta=group["meta"]
        rid,=meta["rows"]
        length,=meta["lengths"]
        gold=meta["reference"][0]
        arms={}
        for depth,window in records[0]["policies"]:
            audit=group["arms"][depth,window,True]
            timed=group["arms"][depth,window,False]
            assert timed["ticks"]==audit["ticks"]
            lane=timed["lanes"][0]
            assert lane["words"]==gold["words"] and len(gold["logits"])==len(gold["kv"])==len(lane["itl_ms"])
            resets=[]
            commits=0
            ticks=timed["ticks"]
            for j,tick in enumerate(ticks):
                for slot,pos,word,guess in tick["commits"]:
                    commits+=1
                    assert slot==0 and pos==length+commits-1 and word==gold["words"][commits]
                    if guess is not None and guess!=word:
                        resets.append(commits)
                        if j+1<len(ticks):
                            assert ticks[j+1]["rows"]==[[0,0,pos+1]]
            assert commits==len(lane["itl_ms"]) and len(resets)==lane["rejected"]
            proposals=audit["issued_proposals"] if window else []
            assert resets==sorted(o["position"]-length+1 for o in proposals if o["outcome"]=="rejected")
            gaps=[round(g*1_000_000) for g in lane["itl_ms"]]
            arms[f"{depth}/{window}"]=dict(window=window,gaps_ns=gaps,resets_after_successors=resets)
        clients[rid]=dict(contract_ns=contracts[rid],arms=arms)
    cdb="1/0"
    base=nearest([g for c in clients.values() for g in c["arms"][cdb]["gaps_ns"]])
    n=sum(len(c["arms"][cdb]["gaps_ns"]) for c in clients.values())
    limit=n-(95*n+99)//100
    panels=[]
    for h in range(1+max(len(c["arms"][cdb]["gaps_ns"]) for c in clients.values())):
        menus={}
        over={}
        paced={}
        for rid,c in clients.items():
            menus[rid]={k:residual(v,h)[0] for k,v in c["arms"].items()}
            over[rid]={k:sum(3*g>2*base for g in gaps) for k,gaps in menus[rid].items()}
            paced[rid]={k:all_within(gaps,c["contract_ns"]) for k,gaps in menus[rid].items()}
        policies=sorted(next(iter(menus.values())))
        by_policy={k:dict(p95_ns=nearest([g for m in menus.values() for g in m[k]]),
                          exceeding=sum(v[k] for v in over.values()),paced_all_itls=sum(v[k] for v in paced.values()))
                   for k in policies}
        chosen={r:min(v,key=lambda k:(v[k],k)) for r,v in over.items()}
        failures=sum(over[r][k] for r,k in chosen.items())
        oracle_p95=best_pooled(menus,n)
        assert (3*oracle_p95<=2*base)==(failures<=limit)
        panels.append(dict(horizon=h,by_policy=by_policy,oracle_p95_ns=oracle_p95,minimum_late=failures,
                           possible_at_gate=failures<=limit,choice_at_gate=chosen,
                           paced_oracle_all_itls=sum(any(v.values()) for v in paced.values())))
    write(output,dict(sources={str(RAW):digest(RAW),str(MANIFEST):digest(MANIFEST)},clients=clients,
                      cdb_p95_ns=base,pooled_intervals=n,max_exceeding_at_p95=limit,panels=panels,
                      minimum_horizon=next(v["horizon"] for v in panels if v["possible_at_gate"]),
                      free_end_flush=dict(upper_bound_positive_gaps=len(clients),peak_successors=max(
                          len(c["arms"][cdb]["gaps_ns"]) for c in clients.values()),
                          identical_timestamp_p95_ns=0 if len(clients)<=limit else None)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
