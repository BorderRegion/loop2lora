"""Compute the exact finite first-sweep KL optimum and compare to equal-quality feasible policies."""

import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path
from statistics import mean

import numpy as np

from logit_direction import digest,read
from matched_response_cost import optimize,qmean,quality
from observed_successors_report import interval
from source_additivity import min_cost


def report(raw,reference,archive,summary,protocol):
    data,ref,old=read(raw),read(reference),read(archive)
    prior=json.loads(summary.read_text())
    if (data[-1].get("positions")!=2048 or digest(protocol)!=data[0]["protocol_sha256"]
            or digest(reference)!=data[0]["reference_sha256"] or digest(archive)!=data[0]["archive_sha256"]
            or prior["inputs_sha256"][reference.name]!=digest(reference) or prior["reference_sha256"]!=digest(archive)):
        raise ValueError("source identity differs")
    paths=["".join(map(str,seq)) for seq in combinations_with_replacement(range(1,5),4)]
    merged=("equal","joint")
    menu=("native4","native5","native6","native7","native8","raw4","zero4","plain_diag","plain_rank",
          "late5","late5_diag","late5_rank","table_raw","lex_diag","lex_rank","sham_diag","sham_rank")
    docs={(r["corpus"],r["i"]):r for r in data if r["kind"]=="document"}
    known={(r["corpus"],r["i"]):r for r in old if r["kind"]=="document"}
    rows={(r["corpus"],r["i"],r["arm"]):r for r in data if r["kind"]=="arm"}
    base={(r["corpus"],r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    prev={(r["corpus"],r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    if (len(docs)!=16 or set(docs)!=set(known) or paths!=data[0]["rules"] or len(rows)!=16*38):
        raise ValueError("not all depth schedules exist")
    oracle_sets={"single_oracle":paths,"all_oracle":(*paths,*merged)}
    choice={o:{} for o in oracle_sets}
    for k,doc in docs.items():
        if (doc["token_sha256"]!=known[k]["token_sha256"] or doc["seed"]!=known[k]["seed"]
                or doc["last_layer_pairs"]!=[55,128,96]):
            raise ValueError("model or reference positions differ")
        for n in menu:
            if n in ("late5","late5_diag","late5_rank","native5","native6"):
                orig={"late5":"raw0","late5_diag":"diag0","late5_rank":"rank0"}.get(n,n)
                rows[(*k,n)]=prev[(*k,orig)]
            else:
                rows[(*k,n)]=base[(*k,n)]
        for name in ("4444","direct_check"):
            if any(rows[(*k,name)][f]!=rows[(*k,"raw4")][f] for f in ("kl","nll","chosen")):
                raise ValueError("late-four control mismatch")
        for o,names in oracle_sets.items():
            idx=np.argmin([rows[(*k,n)]["kl"] for n in names],axis=0)
            at=np.arange(len(idx))
            rows[(*k,o)]={f:np.asarray([rows[(*k,n)][f] for n in names])[idx,at].tolist() for f in ("kl","nll","chosen")}
            choice[o][k]=np.bincount(idx,minlength=len(names))
    prices=prior["matrix_bytes"].copy()
    c4=prices["raw4"]
    prices.update({n:c4 for n in (*paths,*merged,*oracle_sets)})
    more_kv=3*4*2*55*96*2
    avg_more=more_kv*127//2
    names=(*menu,*paths,*merged,*oracle_sets)
    combined={n:[] for n in names}
    domains={}
    for corpus in ("wiki_test","pg19"):
        keys=sorted(k for k in docs if k[0]==corpus)
        scores={}
        for n in names:
            per_doc=[quality(rows,k,n,rows[(*k,"native8")]["chosen"]) for k in keys]
            triple=[qmean(col) for col in zip(*per_doc,strict=True)]
            combined[n].extend(triple)
            scores[n]=dict(kl=float(triple[0]),nll=float(triple[1]),teacher_matches=int(1024*(1-triple[2])))
        front=[]
        for c in sorted({prices[n] for n in menu}):
            y=min(scores[n]["kl"] for n in menu if prices[n]==c)
            if not front or y<front[-1][1]:
                front.append((c/1e9,y))
        rules=(*paths,*merged)
        best=min(rules,key=lambda n:scores[n]["kl"])
        diffs={}
        for n in ("1111","2222","3333","1234",*merged,*oracle_sets):
            dd=[mean(rows[(*k,n)]["kl"])-mean(rows[(*k,"4444")]["kl"]) for k in keys]
            diffs[n]=dict(delta=mean(dd),paired_document_interval=interval(dd))
        oracle={o:dict(kl_only_ratio=min_cost(scores[o]["kl"],front)/(c4/1e9),
                       counts=dict(zip(ns,map(int,sum(choice[o][k] for k in keys))))) for o,ns in oracle_sets.items()}
        domains[corpus]=dict(scores=scores,best_fixed=best,paired_vs_direct=diffs,oracle=oracle,
            max_double_attention_error=max(a["error"] for k in keys for a in docs[k]["checks"]))
    bounds={}
    for n in ("1111","2222","3333","1234","4444",*merged,*oracle_sets):
        lp=optimize(combined,prices,menu,n)
        bounds[n]=dict(**lp,matched_matrix_ratio=lp["mean_GB"]*1e9/c4)
        if n in merged:
            bounds[n]["matrix_plus_increment_ratio"]=lp["mean_GB"]*1e9/(c4+avg_more)
    return dict(revision=data[0]["revision"],wiki_revision=data[0]["wiki_revision"],seconds=data[-1]["seconds"],
                raw_sha256=digest(raw),reference_sha256=digest(reference),archive_sha256=digest(archive),
                prior_sha256=digest(summary),protocol_sha256=digest(protocol),corpora=domains,matched=bounds,
                matrix_bytes_four=c4,additional_kv_bytes_per_past_position=more_kv,additional_kv_bytes_per_panel_token=avg_more)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference","archive","summary","protocol"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
