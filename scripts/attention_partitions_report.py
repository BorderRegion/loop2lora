"""Aggregate paired attention errors by native residual energy for each book and depth."""

import argparse
import json
from pathlib import Path

from core_depth_report import read


BASELINES = ("previous","local","uniform_sparse","uniform_weighted","previous_top_sparse")
CANDIDATES = tuple(f"{support}_{method}" for support in ("uniform","previous_top")
                   for method in ("replace","ratio","value_delta"))


def aggregate(rows,positions):
    if [r["layer"] for r in rows]!=list(range(24)):
        raise ValueError("incomplete physical layer trace")
    keys=set(rows[0]["sse"])
    for r in rows:
        vectors=[r["native_squared"],*r["sse"].values()]
        if set(r["sse"])!=keys or any(len(x)!=len(positions) or min(x)<0 for x in vectors):
            raise ValueError("missing paired output")
    energy=sum(sum(r["native_squared"]) for r in rows)
    totals={k:sum(sum(r["sse"][k]) for r in rows)/energy for k in sorted(keys)}
    if max(r["max_dense_relative"] for r in rows)>=.001:
        raise ValueError("dense attention cross-check failed")
    return totals


def report(raw,reference):
    trace,ref=read(raw),read(reference)
    setup=trace[0]
    if setup["revision"]!=ref[0]["revision"] or setup["prefix"]!=ref[0]["prefix"]:
        raise ValueError("different model or prefix")
    positions=setup["positions"]
    if positions!=[round(4097+j*(setup["prefix"]-1-4097)/31) for j in range(32)]:
        raise ValueError("wrong query positions")
    for t,n,m in zip(positions,setup["local_words"],setup["remote_words"],strict=True):
        start=t//256*256
        if n!=16+t-start+1 or m!=sum(8 for b in range(2,start//8) if b%16==8):
            raise ValueError("wrong local or remote support")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    books={}
    feasible=set(CANDIDATES)
    for doc in (r for r in trace if r["kind"]=="document"):
        name=doc["name"]
        if (doc["token_sha256"],doc["char_offset"])!=(docs[name]["token_sha256"],docs[name]["char_offset"]):
            raise ValueError("different input text")
        result={}
        for depth in (2,3):
            rows=[r for r in trace if r["kind"]=="layer" and r["i"]==doc["i"] and r["depth"]==depth]
            errors=aggregate(rows,positions)
            best=min(BASELINES,key=errors.get)
            gains={k:1-errors[k]/errors[best] for k in CANDIDATES}
            feasible.intersection_update(k for k in gains if gains[k]>=.25)
            result[depth]=dict(relative_sse=errors,strongest_baseline=best,gain_over_strongest=gains,
                               max_dense_relative=max(r["max_dense_relative"] for r in rows))
        elapsed=next(r["seconds"] for r in trace if r["kind"]=="document_complete" and r["i"]==doc["i"])
        books[name]=dict(seconds=elapsed,depths=result)
    seconds=trace[-1]["seconds"]
    if trace[-1]["kind"]!="complete" or seconds>135 or len(books)!=(1 if next(iter(books.values()))["seconds"]>65 else 2):
        raise ValueError("resource protocol mismatch")
    return dict(revision=setup["revision"],books=books,candidates_passing_all=sorted(feasible),seconds=seconds)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
