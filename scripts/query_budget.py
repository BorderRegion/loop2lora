"""Bound full-versus-local query selection on measured prefill attention errors."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from core_depth_report import read


def allocation(ordered, cost, error, energy, limit, fractional=False):
    cap = int(sum(cost.values()) * limit)
    remaining = cap
    saved = 0.
    chosen = 0
    for cell in ordered:
        price = cost[cell]
        if price <= remaining:
            remaining -= price
            saved += error[cell]
            chosen += 1
        elif fractional:
            saved += error[cell] * remaining / price
            remaining = 0
        if remaining == 0:
            break
    return dict(error=(sum(error.values())-saved)/energy,
                far_pair_fraction=(cap-remaining)/sum(cost.values()), whole_queries=chosen)


def table(rows, book, depth, metric):
    return {(r["layer"], j):v for r in rows if r["kind"]=="layer" and r["i"]==book and r["depth"]==depth
            for j,v in enumerate(r["sse"][metric])}


def grouped(values, group):
    total, count = defaultdict(float), defaultdict(int)
    for (l, j), value in values.items():
        k = group(l,j)
        total[k] += value
        count[k] += 1
    return {cell:total[group(*cell)]/count[group(*cell)] for cell in values}


def measure(cost, error, guesses, energy):
    limit = .4
    result = {"uniform_expected": dict(error=(1-limit)*sum(error.values())/energy, far_pair_fraction=limit)}
    for name, predicted in {"oracle":error, **guesses}.items():
        # Fixed tie order independent of error and position magnitude.
        ranks = sorted(cost, key=lambda cell: (-predicted[cell] / cost[cell], (431*cell[0]+73*cell[1])%997, cell))
        result[name] = allocation(ranks,cost,error,energy,limit)
        if name == "oracle":
            result["fractional_oracle"] = allocation(ranks,cost,error,energy,limit,True)
    if any(v["far_pair_fraction"]>limit+1e-10 or v["error"]+1e-10<result["fractional_oracle"]["error"]
           for v in result.values()):
        raise ValueError("relaxation or budget violated")
    return result


def report(raw, comparison, time_budget):
    trace, indices = read(raw), read(comparison)
    timing = json.loads(time_budget.read_text())
    if (trace[0]["revision"] != indices[0]["revision"] or trace[0]["revision"] != timing["revision"]
            or any(trace[0][k]!=indices[0][k] for k in ("positions", "local_words", "prefix", "remote_words"))):
        raise ValueError("different model or probe geometry")
    pos = trace[0]["positions"]
    local = trace[0]["local_words"]
    if len(pos)!=32 or len(local)!=len(pos):
        raise ValueError("incomplete sample")
    far = [p+1-n for p,n in zip(pos,local,strict=True)]
    cost = {(l,j):f for l in range(24) for j,f in enumerate(far)}
    docs = {r["i"]:r for r in trace if r["kind"]=="document"}
    names = {r["i"]:r["name"] for r in indices if r["kind"]=="document"}
    if len(docs)!=2 or any(names[i]!=r["name"] for i,r in docs.items()):
        raise ValueError("different books")
    ordinary = ("uniform_expected", "other_layer", "other_position", "other_layer_quarter", "other_cell")
    advance = set(("previous", "previous_scaled"))
    books = {}
    pair_fraction = (sum(local)+.4*sum(far))/(sum(local)+sum(far))
    for i, doc in docs.items():
        name = doc["name"]
        results = {}
        for depth in (2,3):
            rows = [r for r in trace if r["kind"]=="layer" and r["i"]==i and r["depth"]==depth]
            energy = sum(sum(r["native_squared"]) for r in rows)
            err = table(trace,i,depth,"local")
            other = table(trace,1-i,depth,"local")
            sparse = table(indices,i,depth,"query_sparse")
            if any(keys.keys()!=cost.keys() for keys in (err,other,sparse)) or len(rows)!=24:
                raise ValueError("missing physical layers or queries")
            guesses = dict(other_layer=grouped(other,lambda l,j:l), other_position=grouped(other,lambda l,j:j),
                           other_layer_quarter=grouped(other,lambda l,j:(l,j//8)), other_cell=other)
            if depth==3:
                prev = table(trace,i,2,"local")
                old = grouped(table(trace,1-i,2,"local"),lambda l,j:l)
                target = guesses["other_layer"]
                guesses.update(previous=prev, previous_scaled={k:v*target[k]/max(old[k],1e-12) for k,v in prev.items()})
            paths = measure(cost,err,guesses,energy)
            threshold = 2*sum(sparse.values())/energy
            best = min(ordinary,key=lambda a:paths[a]["error"])
            results[depth] = dict(local_error=sum(err.values())/energy, sparse_error=threshold/2,
                                  best_ordinary=best, arms=paths)
            if depth==2 and paths["fractional_oracle"]["error"]>threshold:
                advance.clear()
            if depth==3:
                for arm in ("previous","previous_scaled"):
                    value = paths[arm]["error"]
                    paths[arm]["gain_vs_best_ordinary"] = 1-value/paths[best]["error"]
                    if value>threshold or value>.8*paths[best]["error"]:
                        advance.discard(arm)
        b = timing["budgets"][name]
        books[name] = dict(loops=results, modeled_aggregate_s=b["two_aggregates_s"]*pair_fraction,
                           extra_time_budget_s=b["all_replacement_budget_s"]-b["two_aggregates_s"]*pair_fraction)
    return dict(revision=trace[0]["revision"], prefix=trace[0]["prefix"], positions=pos, physical_layers=24,
                far_pair_budget=.4, sampled_pair_fraction=pair_fraction, books=books, advance=sorted(advance))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","comparison","time_budget"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
