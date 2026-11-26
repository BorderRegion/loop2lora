"""Exact full-refresh allocation on a fixed table of captured one-token predictions."""

import argparse
import json
from math import floor
from pathlib import Path
from statistics import mean


def evaluate(cheap, full, selected, cheap_ms, full_ms):
    chosen = set(selected)
    prediction = [f if i in chosen else c for i,(c,f) in enumerate(zip(cheap,full))]
    cost = cheap_ms+(full_ms-cheap_ms)*len(chosen)/len(full)
    return dict(refreshes=len(chosen),ms=cost,speed=full_ms/cost,kl=mean(r["kl"] for r in prediction),
                nll_excess=mean(r["nll"]-f["nll"] for r,f in zip(prediction,full)),
                top_agreement=mean(r["top"]==f["top"] for r,f in zip(prediction,full)))


def compare(cheap, full, cheap_ms, full_ms):
    n = len(full)
    if (not 0 < cheap_ms < full_ms or [r["j"] for r in cheap]!=list(range(n))
            or [(r["j"],r["label"]) for r in full] != [(r["j"],r["label"]) for r in cheap]
            or any(r["kl"]!=0 for r in full)):
        raise ValueError("inconsistent timing or positions")
    order = sorted(range(n),key=lambda i:(-cheap[i]["kl"],i))
    curve = [evaluate(cheap,full,order[:k],cheap_ms,full_ms) for k in range(n+1)]
    if any(y["kl"]>x["kl"]+1e-10 for x,y in zip(curve,curve[1:])):
        raise ValueError("KL curve is not monotone")
    targets = {}
    for factor in (1.3,1.5):
        k = floor(n*(full_ms/factor-cheap_ms)/(full_ms-cheap_ms))
        if k < 0:
            targets[str(factor)] = dict(affordable=False)
            continue
        optimum = curve[k]
        if optimum["speed"] < factor or (k<n and curve[k+1]["speed"] >= factor):
            raise ValueError("incorrect integer budget")
        spaced = [(2*j+1)*n//(2*k) for j in range(k)]
        targets[str(factor)] = dict(affordable=True,oracle=optimum,positions=sorted(order[:k]),
                evenly_spaced=evaluate(cheap,full,spaced,cheap_ms,full_ms),
                random_expected_kl=curve[0]["kl"]*(1-k/n))
    return dict(original=curve[0],first_at_kl_002=next(p for p in curve if p["kl"]<=.02),targets=targets)


def main(trace,timing):
    raw = [json.loads(s) for s in trace.read_text().splitlines()]
    speed = json.loads(timing.read_text())
    if raw[-1]["kind"]!="complete" or raw[0]["revision"]!=speed["revision"]:
        raise ValueError("incomplete captures or changed model")
    ms = {arm:min(t["median_ms"] for t in rows.values()) for arm,rows in speed["results"].items()}
    documents = {r["i"]:r["name"] for r in raw if r["kind"]=="document"}
    books = {}
    for i,name in documents.items():
        records = [r for r in raw if r["kind"]=="token" and r["i"]==i]
        arms = {a:sorted((r for r in records if r["arm"]==a),key=lambda r:r["j"]) for a in ms}
        if len(arms["full4"])!=63:
            raise ValueError("missing natural positions")
        books[name] = {a:compare(arms[a],arms["full4"],ms[a],ms["full4"]) for a in ("selected4","full3")}
    return dict(revision=raw[0]["revision"],ms=ms,timing_book=speed["name"],books=books)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("timing",type=Path)
    args = parser.parse_args()
    print(json.dumps(main(args.trace,args.timing),indent=2))
