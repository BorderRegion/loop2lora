"""Recompute mean predictions and certified minimum KLs from the saved per-token evidence."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(capture,fit):
    raw,solved=read(capture),read(fit)
    if raw[0]["revision"]!=solved[0]["revision"]:
        raise ValueError("different teacher revision")
    books={}
    for doc in (r for r in raw if r["kind"]=="document"):
        i=doc["i"]
        items=[r for r in raw if r["kind"]=="token" and r["i"]==i]
        estimates=[r for r in solved if r["kind"]=="token" and r["i"]==i]
        if [r["j"] for r in items]!=list(range(63)) or [r["j"] for r in estimates]!=list(range(63)):
            raise ValueError("incomplete token pairing")
        scores={}
        for name in raw[0]["outputs"]:
            scores[name]=dict(kl=mean(r["arms"][name]["kl"] for r in items),
                              excess_nll=mean(r["arms"][name]["nll"]-r["teacher"]["nll"] for r in items))
        for name in solved[0]["families"]:
            vals=[r["fits"][name] for r in estimates]
            if any(not -.00000001<=v["kl"]-v["lower_kl"]<=.0001 for v in vals):
                raise ValueError("invalid convex certificate")
            scores[name]=dict(kl=mean(v["kl"] for v in vals),lower_kl=mean(v["lower_kl"] for v in vals),
                              max_gap=max(v["gap"] for v in vals),excess_nll=mean(
                                  v["nll"]-r["teacher"]["nll"] for v,r in zip(vals,items,strict=True)))
        books[doc["name"]]=scores
    return dict(revision=raw[0]["revision"],capture_seconds=raw[-1]["seconds"],cpu_seconds=solved[-1]["seconds"],
                books=books,gate=next(r for r in solved if r["kind"]=="gate"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("fit",type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.capture,a.fit),indent=2))
