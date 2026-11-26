"""Check causal remote summaries against their raw, additive, and high-cost reference arms."""

import argparse
import json
from pathlib import Path

from attention_partitions_report import aggregate
from core_depth_report import read


SKETCHES=("centroid","features")
ORDINARY=("local","frozen","centroid_raw","centroid_add","features_raw","features_add")


def report(raw, reference, ranked):
    trace, ground = read(raw),read(reference)
    ranked = json.loads(ranked.read_text())
    if trace[0]!=ground[0] or trace[0]["revision"]!=ranked["revision"]:
        raise ValueError("different model or causal geometry")
    docs=[r for r in trace if r["kind"]=="document"]
    if docs!=[r for r in ground if r["kind"]=="document"][:len(docs)]:
        raise ValueError("book identity differs")
    qualified,plain = set(SKETCHES),set(ORDINARY)
    books={}
    for doc in docs:
        i,name=doc["i"],doc["name"]
        features=next(r for r in trace if r["kind"]=="features" and r["i"]==i)
        if (features["rank"],features["centroid_size"],features["seed"])!=(64,256,75001):
            raise ValueError("changed sketch")
        results={}
        for d in (2,3):
            rows=[r for r in trace if r["kind"]=="layer" and r["i"]==i and r["depth"]==d]
            old=[r for r in ground if r["kind"]=="layer" and r["i"]==i and r["depth"]==d]
            err=aggregate(rows,trace[0]["positions"])
            original=aggregate(old,ground[0]["positions"])
            if any(r["native_squared"]!=s["native_squared"] for r,s in zip(rows,old,strict=True)):
                raise ValueError("changed teacher outputs")
            if abs(err["local"]/original["local"]-1)>.002:
                raise ValueError("different local intervention")
            strong=ranked["books"][name]["depths"][str(d)]["relative_sse"]["query_sparse"]
            best=min(ORDINARY,key=lambda a:err[a])
            gains={a:1-err[a+"_both"]/err[best] for a in SKETCHES}
            qualified.intersection_update(a for a in SKETCHES if gains[a]>=.25 and err[a+"_both"]<=2*strong)
            plain.intersection_update(a for a in ORDINARY if err[a]<=2*strong)
            results[d]=dict(relative_sse=err,best_ordinary=best,gain_vs_best=gains,ranked_attention_sse=strong,
                            max_dense_relative=max(r["max_dense_relative"] for r in rows))
        elapsed=next(r["seconds"] for r in trace if r["kind"]=="document_complete" and r["i"]==i)
        books[name]=dict(loops=results,seconds=elapsed)
    if len(books)!=(1 if next(iter(books.values()))["seconds"]>65 else 2) or trace[-1]["seconds"]>155:
        raise ValueError("resource agreement violated")
    return dict(revision=trace[0]["revision"],books=books,qualified=sorted(qualified) if len(books)==2 else [],
                ordinary_worth_timing=sorted(plain) if len(books)==2 else [],seconds=trace[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference","ranked"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
