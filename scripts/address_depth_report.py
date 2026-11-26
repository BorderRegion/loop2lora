"""Transfer a single, prespecified ordering of risks across whole books."""

import argparse
from itertools import combinations_with_replacement
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read


MODES = ("exit", "entropy", "mass", "matched", "shifted")
ARMS = ("14dense", "134dense", "full4")


def prepare(pairs, ref):
    answers = []
    for r in pairs:
        old = ref[r["i"], r["swap"], r["query"]]
        answers.append((r, old))
    costs = {a:1000*median(old["seconds"][a] for _,old in answers) for a in ARMS}
    fees = {p:max(0., 1000*median(r["seconds"][p]-r["seconds"]["bare"] for r,_ in answers)) for p in MODES}
    robust = sorted({r["query"] for r,_ in answers})
    robust = [q for q in robust if all(old["arms"][t]["margin"]>0 for r,old in answers
                                      for t in ("full4","fp32") if r["query"]==q)]
    return dict(answers=answers,costs=costs,fees=fees,robust=robust)


def evaluate(book, mode, cuts):
    decisions = []
    for r,old in book["answers"]:
        risk = r["risks"][mode]
        a = ARMS[int(risk>cuts[0])+int(risk>cuts[1])]
        decisions.append((r["query"],r["swap"],a,old["arms"][a]))
    return result(book, decisions, book["fees"][mode])


def result(book, decisions, fee):
    costs = book["costs"]
    before = mean(costs[a] for _,_,a,_ in decisions)
    ms = before+fee
    retained = [q for q in book["robust"] if all(v["margin"]>0 for k,_,_,v in decisions if k==q)]
    kl = mean(v["kl"] for *_,v in decisions)
    return dict(ms=ms, mean_kl=kl, lost=sorted(set(book["robust"])-set(retained)), retained=len(retained),
                speed=costs["full4"]/ms, speed_no_fee=costs["full4"]/before, counts={
                    a:sum(k==a for _,_,k,_ in decisions) for a in ARMS},
                quality=len(retained)==len(book["robust"]) and kl<=.10+1e-12)


def calibrated(book, mode):
    values = sorted({r["risks"][mode] for r,_ in book["answers"]})
    edges = [-1e30]+[(a+b)/2 for a,b in zip(values,values[1:])]+[1e30]
    best = None
    for cuts in combinations_with_replacement(edges,2):
        row = evaluate(book,mode,cuts)
        if row["quality"]:
            objective = (row["ms"],row["mean_kl"],cuts)
            if best is None or objective<best[0]:
                best = (objective,row)
    return best[0][-1],best[1]


def report(raw, reference):
    source, old = read(raw), read(reference)
    if source[0]["reference_sha256"]!=hashlib.sha256(reference.read_bytes()).hexdigest():
        raise ValueError("unaligned reference")
    ref = {(r["i"],r["swap"],r["query"]):r for r in old if r["kind"]=="query"}
    books = {}
    for done in (r for r in source if r["kind"]=="document_complete"):
        i = done["i"]
        subset = [r for r in source if r["kind"]=="query" and r["i"]==i]
        if len(subset)!=16:
            raise ValueError("incomplete book")
        books[i] = prepare(subset, ref)
    results = {}
    for i,b in books.items():
        constant = {a:result(b,[(r["query"],r["swap"],a,rr["arms"][a]) for r,rr in b["answers"]],0.)
                    for a in ARMS}
        scores = {r["query"]:{} for r,_ in b["answers"]}
        for r,_ in b["answers"]:
            scores[r["query"]][r["swap"]] = r["risks"]
        switches = {p:median(abs(v[0][p]-v[1][p]) for v in scores.values()) for p in MODES}
        within, transferred = {},{}
        for p in MODES:
            cuts, own = calibrated(b,p)
            within[p] = dict(thresholds=cuts,result=own)
            if (1-i) in books:
                cuts,_ = calibrated(books[1-i],p)
                transferred[p] = dict(thresholds=cuts,result=evaluate(b,p,cuts))
        fastest = min(r["ms"] for r in constant.values() if r["quality"])
        for p in ("exit", "entropy", "mass"):
            if p in transferred and transferred[p]["result"]["quality"]:
                fastest = min(fastest, transferred[p]["result"]["ms"])
        gates = None
        if transferred:
            candidate = transferred["matched"]["result"]
            shifted = transferred["shifted"]["result"]
            gates = dict(quality=candidate["quality"],speed=candidate["speed"]>=1.30,
                         ordinary=candidate["ms"]<=.90*fastest,
                         addresses=not shifted["quality"] or candidate["ms"]<=.90*shifted["ms"])
        results[str(i)] = dict(robust=b["robust"],first_ms=1000*median(r["seconds"]["bare"] for r,_ in b["answers"]),
             costs_ms=b["costs"],fees_ms=b["fees"],constant=constant,median_swap_signal_change=switches,
             same_book=within,other_book=transferred,fastest_quality_baseline_ms=fastest,gates=gates,
             max_state_error=max(r["first_max_change"] for r,_ in b["answers"]),
             max_endpoint_error=max(r["endpoint_logp_error"] for r,_ in b["answers"]))
    return dict(books=results,advance=len(results)==2 and all(all(b["gates"].values()) for b in results.values()),
                complete=source[-1])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("reference",type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.raw,args.reference),indent=2,allow_nan=False))
