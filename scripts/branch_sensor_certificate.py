"""Bound the best sign table with free per-prefix addresses and teacher amplitudes."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import resource
from time import perf_counter
import warnings

import numpy as np
import scipy
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix

from branch_sensor_probe import CELLS, COUNT, RETAIN
from logit_direction import digest
from stable_depth_decisions import DOMAINS


def initial_sign(gain, cell, positive, count):
    mass_pos = np.bincount(cell[positive], weights=gain[positive], minlength=count)
    mass_neg = np.bincount(cell[~positive], weights=gain[~positive], minlength=count)
    return mass_pos >= mass_neg


def witness(gain, cell, positive, sign, limit):
    # Source file sorts each prefix in decreasing teacher benefit.
    eligible = sign[cell] == positive
    used = eligible & (np.cumsum(eligible, axis=1) <= limit)
    return used, gain[used].sum()


def relaxation(gain, cell, positive, tail, count, limit):
    majority = initial_sign(gain, cell, positive, count)
    usable = np.where(majority[cell] == positive, gain, 0.)
    cutoff = np.partition(usable, usable.shape[1] - limit, axis=1)[:, -limit]
    tau = np.maximum(tail, .65 * cutoff)
    rows, cols = np.nonzero(gain > tau[:, None])
    if not len(rows):
        return majority, tau, {"lp_status": "no positive excess"}
    raw_cell = cell[rows, cols]
    active, inverse = np.unique(raw_cell, return_inverse=True)
    orientation = positive[rows, cols]
    excess = gain[rows, cols] - tau[rows]
    n, terms, cells = len(gain), len(excess), len(active)
    # Variables are cell signs x and the node selections y. A positive node
    # requires y <= x, while a negative one requires y <= 1-x.
    j = np.arange(terms)
    variable = cells + j
    link = n + j
    M = coo_matrix((np.r_[np.ones(2 * terms), np.where(orientation, -1., 1.)],
                    (np.r_[rows, link, link], np.r_[variable, variable, inverse])),
                   shape=(n + terms, cells + terms)).tocsr()
    objective = np.r_[np.zeros(cells), -1000. * excess]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        sol = linprog(objective, A_ub=M, b_ub=np.r_[np.full(n, limit), (~orientation).astype(float)],
                      bounds=(0., 1.), method="highs",
                      options={"threads": 1, "time_limit": 11.})
    signs = [majority]
    multipliers = tau
    meta = {"lp_status": int(sol.status), "lp_message": sol.message, "active_terms": terms, "active_cells": cells}
    if sol.success:
        multipliers = tau + np.maximum(0., -sol.ineqlin.marginals[:n] / 1000.)
        for threshold in (.25, .5, .75):
            candidate = majority.copy()
            candidate[active] = sol.x[:cells] >= threshold
            signs.append(candidate)
        meta["relaxation_total_gain"] = float(limit * tau.sum() - sol.fun / 1000.)
    sign = max(signs, key=lambda s: witness(gain, cell, positive, s, limit)[1])
    return sign, multipliers, meta


DENOM = 1 << 1074


def exact_dyadic(value):
    numerator, denominator = float(value).as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


def exact_bounds(gain, cell, positive, tail, baseline, signs, lam, limit):
    """All selections, excesses and sums below are exact for the stored binary64 values."""
    if (np.any(lam < tail) or np.any(tail < 0.) or np.any(gain[:, -1] < tail) or
            np.any(np.diff(gain, axis=1) > 0.) or not np.isfinite(lam).all()):
        raise ValueError("The recorded prefix thresholds fail to bound all omitted terms")
    G = limit * sum(map(exact_dyadic, lam))
    by_sign = {}
    for i, (benefits, groups, pos) in enumerate(zip(gain, cell, positive, strict=True)):
        price = exact_dyadic(lam[i])
        for g, c, p in zip(benefits, groups, pos, strict=True):
            if g <= lam[i]:
                break
            counts = by_sign.setdefault(int(c), [0, 0])
            counts[int(p)] += exact_dyadic(g) - price
    G += sum(max(pair) for pair in by_sign.values())
    unconstrained = sum(map(exact_dyadic, gain[:, :limit].ravel()))
    upper = min(G, unconstrained)
    take, _ = witness(gain, cell, positive, signs, limit)
    lower = sum(map(exact_dyadic, gain[take]))
    total = sum(map(exact_dyadic, baseline))
    if not 0 <= lower <= upper:
        raise ValueError("Feasible choice exceeds a certified upper bound")
    n = len(gain)
    scale = lambda val: float(Fraction(val, n * DENOM))
    return dict(best_kl_at_least=scale(total - upper), witnessed_kl=scale(total - lower),
                unconstrained_best_kl=scale(total - unconstrained), observed_kl=scale(total),
                mean_improvement_upper=scale(upper), witnessed_mean_improvement=scale(lower),
                max_chosen=int(take.sum(1).max()), prefixes_below_capacity=int((take.sum(1) < limit).sum()),
                used_cells=len(by_sign),exact_numerators_hex=[hex(t) for t in (total, lower, upper, G)],
                exact_total_denominator_power=1074)


def toys():
    rng = np.random.default_rng(206)
    for _ in range(16):
        n, width, nc, limit = 3, 10, 5, 2
        g = np.sort(rng.random((n, width)), axis=1)[:, ::-1]
        c = rng.integers(nc, size=g.shape)
        p = rng.random(g.shape) < .5
        base = g.sum(axis=1)
        opt = max(witness(g, c, p, np.array(s), limit)[1] for s in product((False, True), repeat=nc))
        size = 6
        guess, lam, _ = relaxation(g[:, :size], c[:, :size], p[:, :size], g[:, size], nc, limit)
        b = exact_bounds(g[:, :size], c[:, :size], p[:, :size], g[:, size], base, guess, lam, limit)
        if not (n * b["witnessed_mean_improvement"] - 1e-12 <= opt <= n * b["mean_improvement_upper"] + 1e-12):
            raise ValueError("Exhaustive untruncated toy disagrees with bounds from a truncated archive")
    return 16


def main(args):
    start = perf_counter()
    out = args.out
    costs = json.loads((out / "preflight.json").read_text())
    paths = [out / "positions.npz", out / "preflight.json", Path("scripts") / Path(__file__).name]
    with np.load(paths[0], allow_pickle=False) as f:
        fields = {k: f[k] for k in f.files if k.startswith("retained_") or k in ("domain", "tail", "source__kl")}
    if fields["retained_gain"].shape != (896, RETAIN):
        raise ValueError("Unexpected evidence dimensions")
    generated = {}
    archived = dict(np.load(out / "witness.npz", allow_pickle=False)) if args.verify else {}
    expected = json.loads((out / "certificate.json").read_text()) if args.verify else {}
    bound = {}
    for d in DOMAINS:
        m = fields["domain"] == d
        gain, pos, tail, baseline = [fields[k][m] for k in ("retained_gain", "retained_positive", "tail", "source__kl")]
        bound[d] = {}
        for name, size in CELLS.items():
            code = fields["retained_" + name][m]
            prefix = d + "__" + name
            if args.verify:
                sign, lam = archived[prefix + "__sign"], archived[prefix + "__lambda"]
                meta = expected["domains"][d][name]["solver"]
            else:
                sign, lam, meta = relaxation(gain, code, pos, tail, size, COUNT)
                generated[prefix + "__sign"], generated[prefix + "__lambda"] = sign, lam
            b = exact_bounds(gain, code, pos, tail, baseline, sign, lam, COUNT)
            b["maximum_kl_for_price"] = costs[d]["ideal_thirty_two"]["single" if name == "single" else "dual"]["maximum_kl"]
            b["solver"] = meta
            bound[d][name] = b
    if args.verify:
        if bound != expected["domains"] or any(digest(Path(p)) != h for p, h in expected["hashes"].items()):
            raise ArithmeticError("Independent check of released proof data failed")
        print("Verified every archived binary64 bound and the six concrete sign assignments.")
        return
    with (out / "witness.npz").open("xb") as f:
        np.savez_compressed(f, **generated)
    elapsed = perf_counter() - start
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    result = dict(domains=bound, toys=toys(), numpy=np.__version__, scipy=scipy.__version__,
                  seconds=perf_counter() - start, peak_bytes=max(rss, 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                  hashes={str(p): digest(p) for p in [*paths, out / "witness.npz"]})
    if result["seconds"] > 120 or result["peak_bytes"] > 4 * 2**30:
        raise ValueError(f"Certificate budget exceeded after {elapsed:.2f} seconds")
    with (out / "certificate.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args())
