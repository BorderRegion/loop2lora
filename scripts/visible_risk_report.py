"""Test a fixed first-loop risk score at matched refresh counts and at a cross-book threshold."""

import argparse
import json
from pathlib import Path
from statistics import mean

from token_refresh_budget import evaluate


def summarize(capture,original,budget):
    rows = [json.loads(s) for s in capture.read_text().splitlines()]
    raw = [json.loads(s) for s in original.read_text().splitlines()]
    costs = json.loads(budget.read_text())
    if (rows[-1]["kind"]!="complete" or raw[-1]["kind"]!="complete"
            or not rows[0]["revision"]==raw[0]["revision"]==costs["revision"]):
        raise ValueError("incomplete or mismatched evidence")
    check, = [r for r in rows if r["kind"]=="check"]
    if check["native_kl"]>=.005:
        raise ValueError("native first read failed")
    descriptions = {r["i"]:r for r in raw if r["kind"]=="document"}
    seconds = {r["i"]:r["seconds"] for r in rows if r["kind"]=="document_complete"}
    scores, data = {}, {}
    for r in (v for v in rows if v["kind"]=="document"):
        i = r["i"]
        if r["token_sha256"]!=descriptions[i]["token_sha256"] or i not in seconds:
            raise ValueError("invalid natural panel")
        signals = sorted((s for s in rows if s["kind"]=="token" and s["i"]==i),key=lambda s:s["j"])
        full,cheap = (sorted((s for s in raw if s["kind"]=="token" and s["i"]==i and s["arm"]==arm),
                       key=lambda s:s["j"]) for arm in ("full4","selected4"))
        if [s["j"] for s in signals]!=list(range(63)) or len(full)!=63 or len(cheap)!=63:
            raise ValueError("missing positions")
        if any(abs(s["mean_mass"]-mean(s["mass_by_layer"]))>1e-6 for s in signals):
            raise ValueError("mean mass does not match the layer data")
        scores[i] = dict(omitted_mass=[s["mean_mass"] for s in signals],entropy=[s["entropy"] for s in signals],
                         last_surprise=[0.]+[s["nll"] for s in cheap[:-1]])
        data[i] = (cheap,full)
    results = {}
    for i,signals in scores.items():
        arms = {}
        for name,values in signals.items():
            order = sorted(range(63),key=lambda j:(-values[j],j))
            def result(indices):
                return evaluate(*data[i],indices,costs["ms"]["selected4"],costs["ms"]["full4"])
            arm = dict(on_this_book_at_21=result(order[:21]))
            if len(scores)==2:
                other = sorted(scores[1-i][name],reverse=True)
                threshold = (other[20]+other[21])/2
                selected = [j for j,score in enumerate(values) if score>=threshold]
                cross = result(selected)
                arm.update(cross_threshold=threshold,cross=cross,
                           passed=(cross["refreshes"]<=21 and cross["kl"]<=.02 and cross["nll_excess"]<=.05))
            arms[name] = arm
        results[descriptions[i]["name"]] = arms
    return dict(revision=costs["revision"],native_kl=check["native_kl"],seconds=rows[-1]["seconds"],books=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture","original","budget"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(summarize(args.capture,args.original,args.budget),indent=2))
