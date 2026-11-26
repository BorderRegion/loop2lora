"""Maximum coverage of deep decisions by a finite menu of signed contrast steps."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from random import Random

from logit_direction import Interval, digest, interval, read


def cells(fits):
    endpoints = sorted({p for f in fits for p in (f.low, f.high) if p is not None})
    if not endpoints:
        return [Fraction(0)]
    points = [endpoints[0] - 1, endpoints[0]]
    for a, b in zip(endpoints, endpoints[1:]):
        points.extend(((a + b) / 2, b))
    return points + [endpoints[-1] + 1]


def hits(fits, menu):
    return sum(f is not None and any(f.contains(a) for a in menu) for f in fits)


def optimal_menus(fits, budget):
    base = hits(fits, [0])
    corrections = [f for f in fits if f is not None and not f.contains(0)]
    points = cells(corrections)
    ranges = []
    for f in corrections:
        left = 0 if f.low is None else (bisect_right if f.low_open else bisect_left)(points, f.low)
        stop = len(points) if f.high is None else (bisect_left if f.high_open else bisect_right)(points, f.high)
        if stop <= left:
            raise ValueError("nonempty interval has no representative")
        ranges.append((left, stop))
    # With ordered steps p < j an interval hit at j is new iff it starts after p.
    gains = []
    for j in range(len(points)):
        starts = [0] * (j + 1)
        for left, stop in ranges:
            if left <= j < stop:
                starts[left] += 1
        for i in reversed(range(j)):
            starts[i] += starts[i + 1]
        gains.append(starts)
    previous = [0] + [float("-inf")] * len(points)
    parents = []
    menus = {0: (base, [])}
    for k in range(1, min(budget, len(points)) + 1):
        scores, choices = [], []
        for j, increments in enumerate(gains):
            pred = max(range(j + 1), key=lambda p: previous[p] + increments[p])
            choices.append(pred - 1)
            scores.append(previous[pred] + increments[pred])
        parents.append(choices)
        best_j = max(range(len(points)), key=scores.__getitem__)
        optimum = base + int(scores[best_j])
        if optimum == menus[k - 1][0]:
            menus[k] = menus[k - 1]
        else:
            chosen = []
            j = best_j
            for layer in reversed(parents):
                chosen.append(points[j])
                j = layer[j]
            chosen.reverse()
            if optimum != hits(fits, [0, *chosen]):
                raise ValueError("backtracked steps do not attain optimum")
            menus[k] = optimum, chosen
        previous = [float("-inf"), *scores]
    for k in range(len(menus), budget + 1):
        menus[k] = menus[k - 1]
    return menus


def check():
    rng = Random(12401)
    for _ in range(100):
        fits = []
        for _ in range(8):
            a, b = sorted(rng.sample(range(-4, 5), 2))
            fits.append(Interval(None if rng.randrange(5) == 0 else Fraction(a),
                                 None if rng.randrange(5) == 0 else Fraction(b),
                                 bool(rng.randrange(2)), bool(rng.randrange(2))))
        fits.extend((None, Interval(Fraction(1), Fraction(1))))
        menus = optimal_menus(fits, 3)
        points = cells([f for f in fits if f is not None])
        brute = hits(fits, [0])
        for k in (1, 2, 3):
            brute = max([brute, *(hits(fits, [0, *s]) for s in combinations(points, k))])
            if menus[k][0] != brute:
                raise ValueError("dynamic program differs from exhaustive subsets")
    print("100 independent interval sets verified against exhaustive subsets")


def report(args):
    raw = read(args.witnesses)
    prior = json.loads(args.summary.read_text())
    if raw[-1]["kind"] != "complete" or prior["inputs_sha256"]["witnesses.jsonl"] != digest(args.witnesses):
        raise ValueError("different reachability experiment")
    panels = defaultdict(list)
    for doc in (r for r in raw if r["kind"] == "document"):
        panels[doc["corpus"]].extend(interval(w) for w in doc["rows"])
    optimum = {name: optimal_menus(fits, 8) for name, fits in panels.items()}
    corpora = {}
    for name, fits in panels.items():
        other = next(k for k in panels if k != name)
        known = prior["corpora"][name]["all"]
        base = known["native4"]
        ceiling = sum(f is not None for f in fits)
        if base != hits(fits, [0]) or ceiling != known["per_position_oracle"] or len(fits) != known["n"]:
            raise ValueError("native or unrestricted upper bound differs from E123")
        desired = known["native6"]
        table = []
        for k, (hit_count, steps) in optimum[name].items():
            other_steps = optimum[other][k][1]
            table.append(dict(extra_steps=k, best_hits=hit_count, steps=list(map(str, steps)),
                              hits_with_other_panel_steps=hits(fits, [0, *other_steps])))
        corpora[name] = {
            "positions": len(fits), "native4": base, "native6": desired, "ceiling": ceiling,
            "possible_repairs": ceiling - base, "net_needed_for_six": desired - base,
            "max_missed_repairs_plus_harms_at_six": ceiling - desired,
            "minimum_extra_steps_at_six": next((r["extra_steps"] for r in table if r["best_hits"] >= desired), None),
            "minimum_transferred_extra_steps_at_six": next((r["extra_steps"] for r in table
                                                           if r["hits_with_other_panel_steps"] >= desired), None),
            "menus": table,
        }
    return {"inputs_sha256": {p.name: digest(p) for p in (args.witnesses, args.summary)}, "corpora": corpora}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check")
    cmd = sub.add_parser("report")
    cmd.add_argument("witnesses", type=Path)
    cmd.add_argument("summary", type=Path)
    args = parser.parse_args()
    if args.mode == "check":
        check()
    else:
        print(json.dumps(report(args), indent=2, allow_nan=False))
