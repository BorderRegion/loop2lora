"""Exact conditional routing frontiers on complete paired quotation decisions."""

import argparse
import hashlib
from itertools import product
import json
from math import ceil, inf
from pathlib import Path
from statistics import mean, median

from core_depth_report import read


ARMS = ("14dense", "134dense", "full4")
DEPTH = dict(zip(ARMS, "234"))


def actions(pair, shared):
    a, b = pair
    robust = all(r["arms"][t]["margin"] > 0 for r in pair for t in ("full4", "fp32"))
    options = []
    for u, v in product(ARMS, repeat=2):
        if shared and u != v:
            continue
        yes = robust and min(a["arms"][u]["margin"], b["arms"][v]["margin"]) > 0
        gap = a["arms"][u]["kl"] + b["arms"][v]["kl"]
        options.append(((u, v).count(ARMS[0]), (u, v).count(ARMS[1]), int(yes), gap, DEPTH[u] + DEPTH[v]))
    return options


def frontier(groups):
    best = {(0, 0, 0): (0., ())}
    for group in groups:
        after = {}
        for (n2, n3, wins), (loss, path) in best.items():
            for c2, c3, win, diff, code in group:
                key = (n2+c2, n3+c3, wins+win)
                if key not in after or loss+diff < after[key][0]:
                    after[key] = (loss+diff, path+(code,))
        best = after
    return best


def verify(groups):
    small = groups[:3]
    expected = {}
    for path in product(*small):
        counts = tuple(sum(x[i] for x in path) for i in range(3))
        kl = sum(x[3] for x in path)
        expected[counts] = min(kl, expected.get(counts, inf))
    actual = {k:v[0] for k,v in frontier(small).items()}
    if actual.keys() != expected.keys() or any(abs(v-expected[k])>1e-9 for k,v in actual.items()):
        raise ValueError("dynamic program disagrees with exhaustive enumeration")


def amortize(prompt_ms, full_ms, cost_ms):
    def needed(speed):
        savings = full_ms - speed*cost_ms
        return ceil(prompt_ms*(speed-1)/savings) if savings>0 else None
    return dict(speed={str(n):(prompt_ms+n*full_ms)/(prompt_ms+n*cost_ms) for n in (1,8,32)},
                questions_needed={str(s):needed(s) for s in (1.1,1.2,1.3)})


def cheapest(table, n, retained, max_kl, costs, full, three, prefill):
    candidates = []
    for (n2,n3,wins), (loss,path) in table.items():
        if wins < retained or loss/n > max_kl+1e-12:
            continue
        n4 = n-n2-n3
        ms = (n2*costs[0]+n3*costs[1]+n4*costs[2])/n
        candidates.append((ms, loss/n, -wins, (n2,n3,n4), path))
    ms, kl, minus_wins, counts, path = min(candidates)
    return dict(ms=ms, kl=kl, retained=-minus_wins, counts=counts, actions=path,
                speed4=full/ms, speed3=three/ms, cold=amortize(prefill,full,ms))


def report(raw):
    rows = read(raw)
    if rows[-1]["reason"] or len([r for r in rows if r["kind"]=="query"]) != 32:
        raise ValueError("expected all 32 frozen decisions")
    materials = [r for r in rows if r["kind"]=="material"]
    steady = median(r["build_s"] for r in materials if (r["i"],r["swap"])!=(0,0))*1000
    books = {}
    for doc in (r for r in rows if r["kind"]=="document"):
        query = [r for r in rows if r["kind"]=="query" and r["i"]==doc["i"]]
        qids = [r["query"] for r in query if not r["swap"]]
        by_key = {(r["query"], r["swap"]):r for r in query}
        pairs = [(by_key[q,0],by_key[q,1]) for q in qids]
        if len(pairs)!=8 or any((a["gold"],a["foil"]) != (b["foil"],b["gold"]) for a,b in pairs):
            raise ValueError("unmatched counterfactual pairs")
        robust = sum(all(r["arms"][t]["margin"]>0 for r in pair for t in ("full4","fp32")) for pair in pairs)
        n = len(query)
        costs = [1000*median(r["seconds"][a] for r in query) for a in ARMS]
        two, three, full = costs
        if min(1000*median(r["seconds"][a] for r in query) for a in ("14wide","14last")) <= full:
            raise ValueError("sparse paths cannot be discarded by dominance")
        extra = (full-two)/2
        model = {"advance":costs, "after_two":[two,three+extra,full+extra]}
        gaps = {a:mean(r["arms"][a]["kl"] for r in query) for a in ARMS}
        limits = {"0.02":.02, "0.05":.05, "0.10":.10, "0.25":.25, "three":gaps["134dense"], "answers":inf}
        controls = dict(prompt_ms=steady, fixed_cost_ms=costs, fixed_mean_kl=gaps, extra_pass_ms=extra,
                        free_query=amortize(steady,full,0.), all_two=amortize(steady,full,two))
        results = {}
        for name, same in (("text_only",True),("context_oracle",False)):
            groups = [actions(pair,same) for pair in pairs]
            verify(groups)
            table = frontier(groups)
            results[name] = {price: {str(keep): {
                label:cheapest(table,n,keep,threshold,times,full,three,steady) for label,threshold in limits.items()
            } for keep in (robust-1,robust)} for price,times in model.items()}
        books[doc["name"]] = dict(controls=controls, query_order=qids, robust=robust, results=results)
    gates = {price:all(b["results"]["context_oracle"][price][str(b["robust"])]["0.10"]["speed4"]>=1.3
                       for b in books.values()) for price in ("advance","after_two")}
    return dict(input_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(), revision=rows[0]["revision"],
                questions_sha256=rows[0]["questions_sha256"], books=books, gates=gates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2,allow_nan=False))
