"""Certify unrestricted candidate-linear readouts by exact moment matching."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import json
from math import fsum, log
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from scipy.optimize import minimize
from scipy.special import logsumexp

from coda_margin_dynamics import COLS, DOMAINS, collect, design, permute
from completion_frontier import baseline_curve
from logit_direction import digest, read
from source_additivity import affordable_kl, min_cost


METHODS = ("odds", "attention", "ffn", "direct", "permuted")
SLACK = 2e-11


def fit(source, target):
    centered = source[:, 1:] - source[:, 1:].mean(axis=0)
    u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular.min() < 1e-10:
        raise ValueError("rank-deficient candidate observations")
    coord = u * np.sqrt(len(u))
    def cost(theta):
        logits = coord @ theta
        lp = logits - logsumexp(logits)
        return -target @ lp, (np.exp(lp) - target) @ coord
    start = coord.T @ np.log(target) / len(target)
    out = minimize(cost, start, jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 200, "maxcor": 12})
    coef = vt.T @ (out.x * np.sqrt(len(u)) / singular)
    logits = source[:, 1:] @ coef
    proposal = np.exp(logits - logsumexp(logits))
    _, _, order = qr((source * np.sqrt(proposal[:, None])).T, pivoting=True, mode="economic")
    return coef, proposal, order[:source.shape[1]]


def solve_rational(matrix, rhs):
    # All input rows are exact values of stored integers or binary floating point.
    table = [list(row) + [b] for row, b in zip(matrix, rhs, strict=True)]
    n = len(rhs)
    for i in range(n):
        pivot = next(j for j in range(i, n) if table[j][i])
        table[pivot], table[i] = table[i], table[pivot]
        row = table[i]
        for j in range(i + 1, n):
            w = table[j][i] / row[i]
            if w:
                for k in range(i, n + 1):
                    table[j][k] -= w * row[k]
    solution = [Fraction()] * n
    for i in reversed(range(n)):
        solution[i] = (table[i][-1] - sum(table[i][j] * solution[j] for j in range(i + 1, n))) / table[i][i]
    return solution


def feasible(source, mass, proposal, pivots):
    w = list(map(Fraction, mass.tolist()))
    total = sum(w)
    p = [v / total for v in w]
    x = [list(map(Fraction, row)) for row in source.tolist()]
    piv = list(map(int, pivots))
    if len(set(piv)) != source.shape[1]:
        raise ValueError("incorrect number of exact pivots")
    free = sorted(set(range(len(p))) - set(piv))
    delta = [Fraction()] * len(p)
    for i in free:
        delta[i] = Fraction(float(proposal[i])) - p[i]
    rhs = [-sum(x[i][j] * delta[i] for i in free) for j in range(len(piv))]
    corrected = solve_rational([[x[i][j] for i in piv] for j in range(len(piv))], rhs)
    for i, d in zip(piv, corrected, strict=True):
        delta[i] = d
    if any(sum(row[j] * di for row, di in zip(x, delta, strict=True)) for j in range(len(piv))):
        raise ValueError("a required exact moment differs")
    mixture = min([Fraction(1)] + [-pi / di for pi, di in zip(p, delta, strict=True) if di < -pi])
    r = [pi + mixture * di for pi, di in zip(p, delta, strict=True)]
    if min(r) < 0 or sum(r) != 1:
        raise ValueError("invalid exact entropy certificate")
    return p, r, float(mixture)


def entropy(p):
    return -fsum(float(v) * log(float(v)) for v in p if v)


def decimal_entropy(values):
    with localcontext() as ctx:
        ctx.prec = 42
        p = [Decimal(v.numerator) / Decimal(v.denominator) for v in values if v]
        return float(-sum(v * v.ln() for v in p))


def bounds(source, mass, coef, proposal, pivots, long_check, logits=None):
    p, r, mixture = feasible(source, mass, proposal, pivots)
    if logits is None:
        logits = source[:, 1:] @ coef
    lp = logits - logsumexp(logits)
    hp, hr = entropy(p), entropy(r)
    if long_check and max(abs(decimal_entropy(p) - hp), abs(decimal_entropy(r) - hr)) > 1e-13:
        raise ValueError("high precision entropy audit differs")
    pv, rv = np.asarray(p, dtype=float), np.asarray(r, dtype=float)
    lower = hr - hp
    upper = -hp - pv @ lp
    witness_gap = -hr - rv @ lp
    if abs(upper - lower - witness_gap) > 2e-11 or upper < lower - SLACK or witness_gap < -SLACK:
        raise ValueError("dual and conditional KL identity differ")
    return max(0., lower - SLACK), max(0., upper + SLACK), mixture


def run(args):
    raw = read(args.raw)
    old = json.loads(args.outcomes.read_text())
    if (raw[-1]["observations_sha256"] != digest(args.observations)
            or old["hashes"]["raw"] != digest(args.raw) or old["hashes"]["observations"] != digest(args.observations)):
        raise ValueError("wrong Coda evidence")
    archive = dict(np.load(args.observations, allow_pickle=False))
    rows = [r for r in raw if r["kind"] == "document"]
    held = [i for i, r in enumerate(rows) if r["corpus"] in DOMAINS]
    obs = collect(archive, held, "late")
    all_x = design(obs["z"][:, 0])
    raw_mass = archive["late_teacher_mass"][held].reshape(-1, 32).astype(np.float64)
    out_mass = archive["late_teacher_out_mass"][held].ravel().astype(np.float64)
    totals = raw_mass.sum(1) / (raw_mass.sum(1) + out_mass)
    mask = {d: np.repeat([rows[i]["corpus"] == d for i in held], 64) for d in DOMAINS}
    base = [f"{m}{n}" for m in ("native", "late") for n in range(4, 9)] + ["cal5", "native_odds", "late_odds"]
    prices = {name: price / 1e9 for name, price in old["prices"].items()}
    stored = dict(np.load(args.witness, allow_pickle=False)) if args.verify else {}
    report = {}
    for name in METHODS:
        src = permute(all_x) if name == "permuted" else all_x
        features = src[:, :, list(COLS[name])]
        if not args.verify:
            estimates = [fit(x, p / p.sum()) for x, p in zip(features, raw_mass, strict=True)]
            for key, a in zip(("coeff", "proposal", "pivot"), zip(*estimates), strict=True):
                stored[name + "_" + key] = np.stack(a).astype(np.uint8 if key == "pivot" else np.float64)
        details = np.array([bounds(x, p, theta, q, pivot, i % 64 == 0) for i, (x, p, theta, q, pivot) in
                            enumerate(zip(features, raw_mass, *(stored[name + "_" + k] for k in ("coeff", "proposal", "pivot")),
                                          strict=True))])
        intervals = details[:, :2] * totals[:, None] + obs["tail"][:, None]
        if args.verify:
            if not np.array_equal(intervals, stored[name + "_kl"]):
                raise ValueError("archived per-position interval changed")
        else:
            stored[name + "_kl"] = intervals
        by_domain = {}
        for d in DOMAINS:
            lo, hi = intervals[mask[d]].mean(0)
            losses = {n: old["domains"][d][n]["kl"] for n in base}
            curve = baseline_curve(losses, prices)
            cost = prices["late_odds" if name == "odds" else "late_direct"]
            threshold = affordable_kl(cost * 1.15, curve)
            by_domain[d] = dict(low=float(lo), high=float(hi), max_equal_kl_ratio=min_cost(lo, curve) / cost,
                                kl_cutoff_1_15=threshold, low_minus_cutoff=lo-threshold,
                                max_gap=float(np.diff(intervals[mask[d]], axis=1).max()),
                                min_mixture=float(details[mask[d], 2].min()))
            if name in ("direct", "permuted"):
                label = "physical" if name == "direct" else "permuted"
                boxed = old["boxes"][d + "_late"][label]["high"]
                if lo > boxed + 2e-7:
                    raise ValueError("unbounded lower bound exceeds bounded feasible cost")
                by_domain[d]["boxed_high"] = boxed
        report[name] = by_domain
    if not args.verify:
        with args.witness.open("xb") as out:
            np.savez_compressed(out, **stored)
    if args.witness.stat().st_size > 3 * 2**20:
        raise ValueError("certificate exceeds budget")
    return dict(revision=raw[0]["revision"], wiki_revision=raw[0]["wiki_revision"],
                inputs={n: digest(getattr(args, n)) for n in ("raw", "observations", "outcomes", "protocol", "witness")},
                entropy_slack=SLACK, results=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "observations", "outcomes", "protocol", "witness"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--verify", action="store_true")
    print(json.dumps(run(parser.parse_args()), separators=(",", ":"), allow_nan=False))
