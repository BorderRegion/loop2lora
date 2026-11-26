"""Exact scalar intervals for reproducing a deep argmax from two early score vectors."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from math import frexp
from pathlib import Path
from random import Random
from time import perf_counter


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@dataclass(frozen=True)
class Interval:
    low: Fraction | None = None
    high: Fraction | None = None
    low_open: bool = False
    high_open: bool = False

    def contains(self, value):
        return ((self.low is None or value > self.low or (value == self.low and not self.low_open))
                and (self.high is None or value < self.high or (value == self.high and not self.high_open)))


def inequality(target, rival):
    y, prev_y, now_y = target
    i, prev_i, now_i = rival
    now_y, now_i = Fraction(now_y), Fraction(now_i)
    slope = (now_i - Fraction(prev_i)) - (now_y - Fraction(prev_y))
    return slope, now_y - now_i, i < y


def interval(row):
    target = row["target"]
    if row["parallel"] is not None:
        slope, bound, strict = inequality(target, row["parallel"])
        if slope != 0 or not (bound < 0 or (strict and bound == 0)):
            raise ValueError("invalid parallel exclusion witness")
        return None
    endpoints = []
    for name, sign in (("lower", -1), ("upper", 1)):
        rival = row[name]
        if rival is None:
            endpoints.append((None, False))
            continue
        slope, bound, strict = inequality(target, rival)
        if sign * slope <= 0:
            raise ValueError("incorrect endpoint orientation")
        endpoints.append((bound / slope, strict))
    (low, lo_open), (high, hi_open) = endpoints
    if low is not None and high is not None and (low > high or (low == high and (lo_open or hi_open))):
        return None
    return Interval(low, high, lo_open, hi_open)


def integer_scores(previous, current):
    """Put the BF16 scores on a common exact dyadic grid before differencing."""
    import numpy as np

    scores = np.stack((previous, current)).astype(np.float64)
    magnitude = np.abs(scores)
    least = np.min(magnitude, where=magnitude > 0, initial=np.inf)
    shift = 8 - frexp(least)[1] if np.isfinite(least) else 0
    units = np.ldexp(scores, shift)
    if np.max(np.abs(units)) >= 2**49 or not np.array_equal(units, np.rint(units)):
        raise ValueError("native score range exceeds the exact integer comparison")
    return units.astype(np.int64)


def limiting_word(slope, bound, lower):
    import numpy as np

    ids = np.flatnonzero(slope < 0 if lower else slope > 0)
    if not len(ids):
        return None
    # Both integers are exactly representable in FP64. Rounded ratios preserve
    # order. Resolve every equal rounded extremum using exact rational order.
    ratios = bound[ids] / slope[ids]
    extreme = ratios.max() if lower else ratios.min()
    tied = ids[ratios == extreme]
    if len(tied) == 1:
        return int(tied[0])
    candidates = [(Fraction(int(bound[i]), int(slope[i])), int(i)) for i in tied]
    pivot = (max if lower else min)(v for v, _ in candidates)
    # Smallest ID makes the endpoint open if any tight competitor wins the tie.
    return min(i for v, i in candidates if v == pivot)


def witnesses(previous, current, target):
    import numpy as np

    old, now = integer_scores(previous, current)
    change = now - old
    slope, bound = change - change[target], now[target] - now
    parallel = np.flatnonzero((slope == 0) & ((bound < 0) | ((bound == 0) & (np.arange(len(now)) < target))))
    def entry(word):
        return None if word is None else [int(word), float(previous[word]), float(current[word])]
    row = {"target": entry(target), "parallel": None, "lower": None, "upper": None}
    if len(parallel):
        row["parallel"] = entry(parallel[0])
    else:
        row["lower"] = entry(limiting_word(slope, bound, True))
        row["upper"] = entry(limiting_word(slope, bound, False))
    fit = interval(row)
    for a in (-1, 0, 1, 4):
        if (fit is not None and fit.contains(a)) != (int(np.argmax(now + a * change)) == target):
            raise ValueError("interval differs from a direct all-vocabulary argmax")
    return row


def extract(args):
    import numpy as np
    import torch

    start = perf_counter()
    torch.set_num_threads(2)
    capture, reference = read(args.capture), read(args.reference)
    if (capture[-1]["kind"] != "complete" or reference[-1]["kind"] != "complete"
            or capture[0]["reference_sha256"] != digest(args.reference)):
        raise ValueError("incomplete or different native capture")
    controls = {(r["corpus"], r["i"], r["arm"]): r["chosen"] for r in reference if r["kind"] == "arm"}
    count = 0
    with args.output.open("x", buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
        emit(kind="setup", capture_sha256=digest(args.capture), reference_sha256=digest(args.reference),
             numpy=np.__version__, torch=str(torch.__version__), argmax_ties="smallest vocabulary index")
        for rec in (r for r in capture if r["kind"] == "document"):
            path = args.scratch / rec["scratch_name"]
            key = rec["corpus"], rec["i"]
            if digest(path) != rec["score_sha256"]:
                raise ValueError("different early scores")
            data = torch.load(path, map_location="cpu", weights_only=True)
            old, now = (data[k].float().numpy() for k in (3, 4))
            if (old.shape != (rec["positions"], 65536) or now.shape != old.shape
                    or now.argmax(1).tolist() != controls[key + ("bf4",)]):
                raise ValueError("different native four-loop scores")
            results = [witnesses(a, b, y) for a, b, y in zip(old, now, controls[key + ("bf8",)], strict=True)]
            emit(kind="document", corpus=key[0], i=key[1], token_sha256=rec["token_sha256"], rows=results)
            count += len(results)
        if count != capture[-1]["positions"]:
            raise ValueError("missing positions")
        emit(kind="complete", positions=count, seconds=perf_counter() - start)


def coverage(intervals, value):
    return sum(fit is not None and fit.contains(value) for fit in intervals)


def most_overlap(intervals):
    # At each endpoint distinguish starts/ends which do or do not include it.
    events = defaultdict(lambda: [0, 0, 0, 0])
    before = 0
    for fit in intervals:
        if fit is None:
            continue
        if fit.low is None:
            before += 1
        else:
            events[fit.low][int(fit.low_open)] += 1
        if fit.high is not None:
            events[fit.high][2 + int(fit.high_open)] += 1
    zero = Fraction(0)
    candidates = [(coverage(intervals, zero), zero)]
    knots = sorted(events)
    if knots:
        candidates.append((before, knots[0] - 1))
    for i, point in enumerate(knots):
        start_closed, start_open, end_closed, end_open = events[point]
        at = before + start_closed - end_open
        before = at + start_open - end_closed
        following = (point + knots[i + 1]) / 2 if i + 1 < len(knots) else point + 1
        candidates.extend(((at, point), (before, following)))
    hits, best = max(candidates, key=lambda x: (x[0], -abs(x[1]), -x[1]))
    if hits != coverage(intervals, best):
        raise ValueError("interval sweep differs from direct count")
    return hits, best


def counts(rows):
    fits = [r["fit"] for r in rows]
    repairs = [r for r in rows if not r["four"] and r["five"]]
    return {
        "n": len(rows), "native4": sum(r["four"] for r in rows), "native5": sum(r["five"] for r in rows),
        "native6": sum(r["six"] for r in rows), "per_position_oracle": sum(f is not None for f in fits),
        "nonnegative_step_oracle": sum(f is not None and (f.high is None or f.high > 0 or f.contains(0)) for f in fits),
        "repairs_at_five": len(repairs), "reachable_repairs_at_five": sum(r["fit"] is not None for r in repairs),
    }


def summarize(args):
    reference, raw, capture = read(args.reference), read(args.witnesses), read(args.capture)
    if (raw[-1]["kind"] != "complete" or raw[0]["reference_sha256"] != digest(args.reference)
            or raw[0]["capture_sha256"] != digest(args.capture)):
        raise ValueError("incomplete or different evidence")
    choices = {(r["corpus"], r["i"], r["arm"]): r["chosen"] for r in reference if r["kind"] == "arm"}
    gaps = {(r["corpus"], r["i"]): r["margin"] for r in reference if r["kind"] == "geometry" and r["source"] == "bf4"}
    ids = {(r["corpus"], r["i"]): r["token_sha256"] for r in reference if r["kind"] == "document"}
    panels = defaultdict(list)
    for doc in (r for r in raw if r["kind"] == "document"):
        key = doc["corpus"], doc["i"]
        if doc["token_sha256"] != ids[key]:
            raise ValueError("different reference context")
        fields = [choices[key + (arm,)] for arm in ("bf4", "bf5", "bf6", "bf8")]
        for w, four, five, six, y, gap in zip(doc["rows"], *fields, gaps[key], strict=True):
            fit = interval(w)
            if w["target"][0] != y or (fit is not None and fit.contains(0)) != (four == y):
                raise ValueError("target or zero-step decision differs")
            panels[key[0]].append(dict(fit=fit, four=four == y, five=five == y, six=six == y, gap=gap))
    if {k: len(v) for k, v in panels.items()} != {"wiki_test": 1536, "pg19": 2048}:
        raise ValueError("incomplete corpus")
    intervals = {k: [r["fit"] for r in v] for k, v in panels.items()}
    best = {k: most_overlap(v) for k, v in intervals.items()}
    corpora = {}
    for name, rows in panels.items():
        other = next(k for k in panels if k != name)
        hits, value = best[name]
        corpora[name] = {
            "all": counts(rows), "near_gap_le_0.5": counts([r for r in rows if r["gap"] <= .5]),
            "wide_gap_gt_2": counts([r for r in rows if r["gap"] > 2]),
            "best_shared_step": str(value), "best_shared_hits": hits,
            "step_from_other_panel": str(best[other][1]), "other_panel_hits": coverage(intervals[name], best[other][1]),
            "fixed_hits": {str(a): coverage(intervals[name], a) for a in (-1, 0, 1, 4)},
        }
    return {
        "model_and_data": {k: capture[0][k] for k in ("revision", "wiki_revision", "wiki_test_sha256", "pg19_panel_sha256")},
        "inputs_sha256": {p.name: digest(p) for p in (args.capture, args.reference, args.witnesses)},
        "corpora": corpora,
    }


def check():
    import numpy as np

    rng = Random(123824)
    comparisons = 0
    for _ in range(100):
        old = np.array([rng.randint(-3, 3) for _ in range(8)])
        now = np.array([rng.randint(-3, 3) for _ in range(8)])
        line = [int(v) for v in now - old]
        roots = {Fraction(int(now[i] - now[j]), line[j] - line[i])
                 for i in range(8) for j in range(i) if line[j] != line[i]}
        knots = sorted(roots | {Fraction(0)})
        samples = [knots[0] - 1, *knots, *((a + b) / 2 for a, b in zip(knots, knots[1:])), knots[-1] + 1]
        fits = [interval(witnesses(old, now, y)) for y in range(8)]
        multiset = [fits[rng.randrange(8)] for _ in range(12)]
        if most_overlap(multiset)[0] != max(coverage(multiset, a) for a in samples):
            raise ValueError("maximum common coverage differs from exact enumeration")
        for a in samples:
            winner = max(range(8), key=lambda i: int(now[i]) + a * line[i])
            if [i for i, fit in enumerate(fits) if fit is not None and fit.contains(a)] != [winner]:
                raise ValueError("analytic winner differs from exact enumeration")
            comparisons += 1
    print(f"{comparisons} exact cells/endpoints and 100 independent interval sweeps verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check")
    for mode, fields in (("extract", ("capture", "reference", "scratch", "output")),
                         ("report", ("capture", "reference", "witnesses"))):
        command = sub.add_parser(mode)
        for field in fields:
            command.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.mode == "check":
        check()
    elif args.mode == "extract":
        extract(args)
    else:
        print(json.dumps(summarize(args), indent=2, allow_nan=False))
