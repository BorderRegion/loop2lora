"""Bracket the best frozen-trace teacher KL under a measured whole-token time budget."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read


def hull(choices, costs):
    chain = []
    for arm in sorted(choices,key=lambda a:(costs[a],choices[a]["kl"])):
        if chain and (costs[arm]==costs[chain[-1]] or choices[arm]["kl"]>=choices[chain[-1]]["kl"]):
            continue
        while len(chain)>=2:
            a,b = chain[-2:]
            first = (choices[a]["kl"]-choices[b]["kl"])/(costs[b]-costs[a])
            second = (choices[b]["kl"]-choices[arm]["kl"])/(costs[arm]-costs[b])
            if first>second:
                break
            chain.pop()
        chain.append(arm)
    return chain


def solve(tokens, costs, budget):
    choice, edges = [], []
    for j,row in enumerate(tokens):
        frontier = hull(row,costs)
        choice.append(frontier[0])
        for a,b in zip(frontier,frontier[1:]):
            duration = costs[b]-costs[a]
            gain = row[a]["kl"]-row[b]["kl"]
            edges.append((gain/duration,j,a,b,duration,gain))
    n = len(choice)
    remaining = n*budget-sum(costs[a] for a in choice)
    if remaining<0:
        raise ValueError("budget lower than cheapest available action")
    fractional_gain,price,partial = 0.,0.,None
    for slope,j,a,b,duration,gain in sorted(edges,reverse=True):
        if choice[j]!=a:
            raise ValueError("broken lower-hull order")
        if duration>remaining:
            price = slope
            fraction = remaining/duration
            fractional_gain = fraction*gain
            partial = dict(j=j,cheaper=a,dearer=b,fraction=fraction)
            break
        choice[j] = b
        remaining -= duration
    kl = mean(row[a]["kl"] for row,a in zip(tokens,choice))
    lower = kl-fractional_gain/n
    dual = mean(min(v["kl"]+price*(costs[a]-budget) for a,v in row.items()) for row in tokens)
    ms = mean(costs[a] for a in choice)
    if abs(lower-dual)>1e-8 or ms>budget+1e-8:
        raise ValueError("invalid relaxed optimum or integer witness")
    return dict(budget_ms=budget,kl_lower=lower,dual_check=dual,discrete_kl=kl,discrete_ms=ms,
                discrete_nll_excess=mean(row[a]["nll"]-row["full4"]["nll"] for row,a in zip(tokens,choice)),
                actions=dict(Counter(choice)),chosen=choice,partial=partial)


def curve(tokens,costs):
    low,high=min(costs.values()),max(costs.values())
    for _ in range(44):
        mid=(low+high)/2
        if solve(tokens,costs,mid)["kl_lower"]<=.02:
            high=mid
        else:
            low=mid
    return dict(costs=dict(costs),budgets={str(s):solve(tokens,costs,costs["shared4096"]/s) for s in (1.3,1.5)},
                minimum_relaxed_ms_at_kl_02=high,max_relaxed_speed_at_kl_02=costs["shared4096"]/high)


def report(depth_path,wide_path,blocks_path,native_path):
    depth,wide,blocks,native = (read(p) for p in (depth_path,wide_path,blocks_path,native_path))
    if len({d[0]["revision"] for d in (depth,wide,blocks,native)})!=1:
        raise ValueError("different teachers")
    books={}
    for doc in (r for r in depth if r["kind"]=="document"):
        i=doc["i"]
        tokens=[{} for _ in range(63)]
        costs={}
        def add(table,arms):
            origin=next(r for r in table if r["kind"]=="document" and r["i"]==i)
            if origin["token_sha256"]!=doc["token_sha256"]:
                raise ValueError("different contexts")
            for arm in arms:
                results=[r for r in table if r["kind"]=="token" and r["i"]==i and r["arm"]==arm]
                if [r["j"] for r in results]!=list(range(len(tokens))):
                    raise ValueError("missing token records")
                for j,r in enumerate(results):
                    tokens[j][arm]=r
                costs[arm]=median(r["ms"] for r in results[7:])
        add(depth,("shared2","shared3","full4"))
        add(wide,("shared4096","per_loop4096"))
        main=curve(tokens,costs)
        add(wide,[a for a in wide[0]["arms"] if a not in costs])
        add(blocks,[a for a in blocks[0]["arms"] if a not in costs and a!="all_mean4096"])
        add(native,("full3",))
        costs["full3"]=.75*costs["full4"]
        if any(len({r["label"] for r in row.values()})!=1 or row["full4"]["kl"]!=0 for row in tokens):
            raise ValueError("inconsistent labels or teacher")
        books[doc["name"]]=dict(primary=main,expanded=curve(tokens,costs))
    return dict(revision=depth[0]["revision"],books=books)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("depth","wide","blocks","native"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.depth,args.wide,args.blocks,args.native),indent=2))
