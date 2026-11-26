"""Verify calibration membership and score strictly held-out causal history probes."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(path):
    raw = read(path)
    setup = raw[0]
    docs = {(r["corpus"],r["i"]):r for r in raw if r["kind"]=="document"}
    expected = {(c,i) for c in ("wiki","pg19") for i in range(4)}
    if set(docs) != expected or len({r["token_sha256"] for r in docs.values()})!=len(expected):
        raise ValueError("overlapping or missing documents")
    for key,doc in docs.items():
        if doc["split"] != ("train" if key[1]<2 else "test"):
            raise ValueError("incorrect partition")
    train = [r for r in raw if r["kind"]=="train"]
    for n,r in enumerate(train,1):
        pos = r["positions"]
        if (r["step"] != n or docs[r["corpus"],r["i"]]["split"]!="train" or len(set(pos))!=setup["batch"]
                or min(pos)<64 or max(pos)>=setup["prefix"]):
            raise ValueError("different calibration draw")
    weights = next(r for r in raw if r["kind"]=="weights")
    if weights["steps"]!=len(train) or len(train) not in (12,24):
        raise ValueError("missing optimization steps")
    for arm,n in (("separate",2),("coupled",3)):
        coefficients=weights["coefficients"][arm]
        if len(coefficients)!=24 or any(len(layer)!=16 or any(len(head)!=n for head in layer) for layer in coefficients):
            raise ValueError("missing coefficients")
    checks = [r for r in raw if r["kind"]=="native_check"]
    if {(r["corpus"],r["i"]) for r in checks}!=expected or any(r["mean_kl"]>=.001 or r["max_kl"]>=.01 for r in checks):
        raise ValueError("native fidelity requirement failed")
    books = {"wiki":[], "pg19":[]}
    evaluations = [r for r in raw if r["kind"]=="evaluation"]
    if {(r["corpus"],r["i"]) for r in evaluations}!={k for k in docs if k[1]>=2}:
        raise ValueError("missing held-out data")
    for r in evaluations:
        teacher = r["scores"]["full4"]
        article = {}
        for arm,values in r["scores"].items():
            if any(len(x)!=setup["scored"] for x in values.values()):
                raise ValueError("incomplete scores")
            article[arm] = dict(kl=mean(values["kl"]), nll_excess=mean(a-b for a,b in zip(values["nll"],teacher["nll"],strict=True)),
                                top_matches=sum(a==b for a,b in zip(values["top"],teacher["top"],strict=True)))
        books[r["corpus"]].append(article)
    groups = {c:{arm:{k:mean(d[arm][k] for d in ds) for k in scores} for arm,scores in ds[0].items()}
              for c,ds in books.items()}
    go = all(g["coupled"]["kl"]<=min(.85*g["separate"]["kl"],.025,1.1*g["134"]["kl"])
             and g["coupled"]["nll_excess"]<=.05 for g in groups.values())
    return dict(revision=setup["revision"],groups=groups,advance=go,steps=len(train),
                worst_native_token_kl=max(r["max_kl"] for r in checks),
                largest_document_native_kl=max(r["mean_kl"] for r in checks),seconds=raw[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2))
