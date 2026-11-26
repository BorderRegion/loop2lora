"""Bound teacher-informed routing with or without the requirement that past KV addresses exist."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read
from depth_routing_bound import curve


def optimize(losses, times, allowed, price):
    """Minimize KL + price * time. With price=None, minimize time and break ties by KL."""
    width = len(times)
    prior = [(0., 0., 0.)] * width
    trail = []
    for row in losses:
        parents = [min(sources, key=prior.__getitem__) for sources in allowed]
        current = []
        for a,p in enumerate(parents):
            _, elapsed, error = prior[p]
            elapsed += times[a]
            error += row[a]
            objective = elapsed if price is None else error + price*elapsed
            current.append((objective, elapsed, error))
        prior = current
        trail.append(parents)
    at = min(range(width), key=prior.__getitem__)
    _, elapsed, error = prior[at]
    path = []
    for parents in reversed(trail):
        path.append(at)
        at = parents[at]
    return error/len(trail), elapsed/len(trail), path[::-1]


def describe(result, panel):
    kl, ms, path = result
    names, masks, nll = panel
    runs = []
    for j, a in enumerate(path):
        if j == 0 or a != path[j-1]:
            runs.append([j, names[a]])
    missing = sum(bool(masks[a] & ~masks[b]) for b,a in zip(path, path[1:]))
    return dict(kl=kl, ms=ms, nll_excess=mean(row[a] for row,a in zip(nll,path,strict=True)),
                switches_requiring_unwritten_slots=missing, runs_starting_at=runs)


def envelope(losses, times, allowed, panel, *, time_budget=None, target_kl=None):
    """Bracket the supporting whole-schedule mixtures and verify against their Lagrangian dual."""
    lowest = optimize(losses, times, allowed, 0.)
    fastest = optimize(losses, times, allowed, None)
    if time_budget is not None:
        target, coord, metric = time_budget, 1, 0
        crosses = lambda v: v[1] <= target
        solved = lowest if lowest[1] <= target else None
        if fastest[1] > target:
            raise ValueError("unreachable time budget")
    else:
        target, coord, metric = target_kl, 0, 1
        crosses = lambda v: v[0] >= target
        solved = fastest if fastest[0] <= target else None
        if lowest[0] > target:
            raise ValueError("unreachable quality target")
    if solved is not None:
        return dict(bound=solved[metric], discrete=describe(solved, panel), dual_gap=0.)
    left, right = 0., 1.
    slow, fast = lowest, optimize(losses, times, allowed, right)
    while not crosses(fast):
        right *= 2
        fast = optimize(losses, times, allowed, right)
    for _ in range(52):
        price = (left+right)/2
        candidate = optimize(losses, times, allowed, price)
        if crosses(candidate):
            right, fast = price, candidate
        else:
            left, slow = price, candidate
    price = (left+right)/2
    fraction = (target-slow[coord])/(fast[coord]-slow[coord])
    primal = slow[metric] + fraction*(fast[metric]-slow[metric])
    optimum = optimize(losses, times, allowed, price)
    lagrangian = optimum[0] + price*optimum[1]
    dual = lagrangian-price*target if time_budget is not None else (lagrangian-target)/price
    if not -1e-8 <= fraction <= 1+1e-8 or abs(primal-dual) > 1e-7:
        raise ValueError("inconsistent whole-schedule convex envelope")
    discrete = fast if time_budget is not None else slow
    return dict(bound=primal, dual_gap=primal-dual, price=price, fast_fraction=fraction,
                discrete=describe(discrete,panel), other_endpoint=describe(slow if discrete is fast else fast,panel))


def relations(masks, monotone):
    return [[b for b,old in enumerate(masks) if not monotone or new & ~old == 0] for new in masks]


def verify_small():
    losses = [[0., .2, .4], [.8, .1, .6], [.02, .7, .06], [.3, .4, .11]]
    times, masks = [5., 3., 2.], [7, 3, 5]
    for monotone in (False, True):
        allowed = relations(masks, monotone)
        for price in (0., .017, .07, .3, 2.):
            value, duration, path = optimize(losses, times, allowed, price)
            all_paths = (p for p in product(range(3), repeat=len(losses))
                         if all(b in allowed[a] for b,a in zip(p,p[1:])))
            best = min(mean(row[a]+price*times[a] for row,a in zip(losses,p)) for p in all_paths)
            if abs(value+price*duration-best) > 1e-10 or any(b not in allowed[a] for b,a in zip(path,path[1:])):
                raise ValueError("dynamic program failed exhaustive check")


def scenarios(entries, teacher):
    names = list(entries)
    masks, samples = zip(*(entries[a] for a in names))
    times = [median(r["ms"] for r in rows[7:]) for rows in samples]
    losses = [[rows[j]["kl"] for rows in samples] for j in range(len(teacher))]
    nll = [[rows[j]["nll"]-t["nll"] for rows in samples] for j,t in enumerate(teacher)]
    if any([(r["j"], r["label"]) for r in rows] != [(t["j"], t["label"]) for t in teacher] for rows in samples):
        raise ValueError("different observed targets")
    base = times[names.index("shared4096")]
    base_kl = mean(r["kl"] for r in entries["shared4096"][1])
    panel = names, masks, nll
    result = dict(cost_ms=dict(zip(names,times)), wide_reference_kl=base_kl)
    for mode in ("free", "monotone"):
        allowed = relations(masks, mode == "monotone")
        budgets = {str(s): envelope(losses,times,allowed,panel,time_budget=base/s) for s in (1.3,1.5)}
        quality = envelope(losses,times,allowed,panel,target_kl=.02)
        matched = envelope(losses,times,allowed,panel,target_kl=base_kl)
        result[mode] = dict(budgets=budgets, ms_at_kl_02=quality, speed_at_kl_02=base/quality["bound"],
                            ms_at_wide_kl=matched, speed_at_wide_kl=base/matched["bound"])
    rows = [dict(zip(names,observations)) for observations in zip(*samples,strict=True)]
    old = curve(rows, dict(zip(names,times)))
    if abs(old["minimum_relaxed_ms_at_kl_02"]-result["free"]["ms_at_kl_02"]["bound"]) > 1e-7:
        raise ValueError("free model differs from independent token-hull solver")
    for s, v in old["budgets"].items():
        free, limited = (result[k]["budgets"][s]["bound"] for k in ("free","monotone"))
        if abs(v["kl_lower"]-free) > 1e-7 or limited < free-1e-8:
            raise ValueError("invalid relaxation order")
    return result


def mask(addresses):
    return sum(1 << j for j in set(addresses))


def report(core, wide, transport, cuts):
    verify_small()
    core, wide, transport, cuts = map(read, (core, wide, transport, cuts))
    if len({r[0]["revision"] for r in (core,wide,transport,cuts)}) != 1:
        raise ValueError("different teachers")
    books = {}
    for doc in (r for r in core if r["kind"] == "document"):
        i = doc["i"]
        entries = {}
        def add(name, source, key, value, addresses):
            origin = next(r for r in source if r["kind"] == "document" and r["i"] == i)
            if origin["token_sha256"] != doc["token_sha256"]:
                raise ValueError("different prompt history")
            rows = [r for r in source if r["kind"] == "token" and r["i"] == i and r[key] == value]
            if [r["j"] for r in rows] != list(range(63)):
                raise ValueError("incomplete path")
            entries[name] = (mask(addresses), rows)
        def add_cut(p):
            arm = next(r for r in cuts if r["kind"] == "arm_complete" and (r["i"], r["p"]) == (i,p))
            add(f"cut{p}", cuts, "p", p, arm["first_token_kv_slots"])
        add("shared2",core,"arm","shared2",range(48))
        add("shared3",core,"arm","shared3",range(72))
        add("full4",core,"arm","full4",range(96))
        add("shared4096",wide,"arm","shared4096",range(96))
        add("per_loop4096",wide,"arm","per_loop4096",range(96))
        add_cut(0)
        teacher = entries["full4"][1]
        book = {"common": scenarios(entries,teacher)}
        if i == 0:
            add("14",transport,"arm","14",[*range(24), *range(72,96)])
            for p in (24,1,12,20):
                add_cut(p)
            book["first_book_extra"] = scenarios(entries,teacher)
        books[doc["name"]] = book
    return dict(revision=core[0]["revision"], books=books)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("core","wide","transport","cuts"):
        parser.add_argument(name,type=Path)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2))
