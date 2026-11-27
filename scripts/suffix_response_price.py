"""Price genuine changes caused by one earlier recurrent entry at a fixed endpoint."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import xlogy

from coda_margin_dynamics import DOMAINS, coarse_log_probs, collect, common_policy, vectors
from completion_frontier import baseline_curve
from logit_direction import digest, read
from source_additivity import min_cost
from unbounded_margin_observations import bounds, fit


CASES = {"free5": (4, 5), "paid5": (5, 5), "paid6": (6, 6)}


def changes(o):
    eta = o["z"][..., 0]
    return np.diff(eta - eta.mean(axis=-1, keepdims=True), axis=1)


def decay(train):
    diff = changes(train)
    weights = np.exp(coarse_log_probs(train["z"][:, 0, :, 0]))[:, None, :-1]
    ratio = np.sum(weights * diff[:, :-1] * diff[:, 1:]) / np.sum(weights * diff[:, :-1] ** 2)
    return float(np.clip(ratio, 0., 1.)), float(ratio)


def move(obs, k, r):
    diff = changes(obs)
    current = diff[:, k - 5]
    scale = sum(r ** j for j in range(1, 9 - k))
    local = None
    if k == 6:
        rr = np.full_like(current, r)
        np.divide(current, diff[:, 0], out=rr, where=np.abs(diff[:, 0]) >= 1 / 16)
        rr = np.clip(rr, 0., 1.)
        local = current * (rr + rr * rr)
    return current, scale, local


def lock_peak(base, change):
    scores = base + change
    return scores + (base.max(1, keepdims=True) - scores.max(1, keepdims=True))


def scalar(base, direction, p):
    def loss(a):
        return float(-np.einsum("nk,nk->", p, coarse_log_probs(lock_peak(base, a * direction))) / len(p))
    # Peak preservation introduces kinks at changes of winner. Retain the best calibration interval.
    grid = np.linspace(-4., 4., 17)
    values = [loss(a) for a in grid]
    j = int(np.argmin(values))
    result = minimize_scalar(loss, bounds=(grid[max(0, j-1)], grid[min(len(grid)-1, j+1)]), method="bounded")
    return float(result.x if result.fun < values[j] else grid[j])


def policies(train, obs, case, r):
    b, k = CASES[case]
    base, tbase = obs["z"][:, b-4, :, 0], train["z"][:, b-4, :, 0]
    d, scale, local = move(obs, k, r)
    td, _, _ = move(train, k, r)
    source = {"temperature": base - base.mean(1, keepdims=True), "direct": d, "permuted": np.roll(d, 1, axis=1)}
    training = {"temperature": tbase - tbase.mean(1, keepdims=True), "direct": td, "permuted": np.roll(td, 1, axis=1)}
    coefficients = {key: scalar(tbase, val, train["p"]) for key, val in training.items()}
    shifts = {key: coefficients[key] * val for key, val in source.items()}
    shifts["geometric"] = d * (scale + int(b < k))
    if local is not None:
        shifts["local"] = local
    return {n: lock_peak(base, val) for n, val in shifts.items()}, coefficients


def measure(base, eta, native, obs, labels, target):
    if np.max(np.abs(base.max(1) - eta.max(1))) > 2e-12:
        raise ValueError("candidate response changed the maximum against outside words")
    base_lp, lp = coarse_log_probs(base), coarse_log_probs(eta)
    delta = lp - base_lp
    kl = native["kl"] - (obs["p"] * delta).sum(1)
    gold = obs["ids"] == labels[:, None]
    col = np.where(gold.any(1), gold.argmax(1), 32)
    nll = native["nll"] - delta[np.arange(len(eta)), col]
    inside_won = (obs["ids"] == native["chosen"][:, None]).any(1)
    winner = np.min(np.where(eta == eta.max(1, keepdims=True), obs["ids"], 65536), axis=1)
    chosen = np.where(inside_won, winner, native["chosen"])
    return dict(kl=kl, nll=nll, chosen=chosen), dict(kl=float(kl.mean()), nll=float(nll.mean()),
            matches=int(np.sum(chosen == target)), fixed=int(np.sum((chosen == target) & (native["chosen"] != target))),
            broken=int(np.sum((chosen != target) & (native["chosen"] == target))))


def rational_basis(source):
    # Reveal any independent rounding-scale column before unbounded coefficients can magnify it.
    basis, pivots, retained = [], [], []
    for j, col in enumerate(source.T):
        v = list(map(Fraction, col.tolist()))
        for row, pivot in zip(basis, pivots, strict=True):
            coeff = v[pivot]
            v = [a - coeff * b for a, b in zip(v, row, strict=True)]
        p = max(range(len(v)), key=lambda i: abs(v[i]))
        if v[p]:
            basis.append([a / v[p] for a in v])
            pivots.append(p)
            retained.append(j)
    return list(zip(*basis)), retained


def certify(obs, masses, total, native, case, r):
    b, k = CASES[case]
    base = obs["z"][:, b-4, :, 0]
    d, _, local = move(obs, k, r)
    columns = [np.ones_like(d), base, d]
    if k == 6:
        columns.extend((changes(obs)[:, 0], local))
    source = np.stack(columns, axis=2)
    coarse = np.sum(xlogy(obs["p"], obs["p"]) - obs["p"] * coarse_log_probs(base), axis=1)
    tail = native["kl"] - coarse
    if tail.min() < -2e-5:
        raise ValueError("full distribution tail lost probability")
    output = []
    certificates = []
    for i, (x, p) in enumerate(zip(source, masses, strict=True)):
        stored_theta = np.zeros(x.shape[1] - 1)
        stored_pivot = np.full(x.shape[1], 255, dtype=np.uint8)
        centered = x[:, 1:] - x[:, 1:].mean(0)
        special = np.linalg.svd(centered, compute_uv=False)[-1] < 1e-9
        if special:
            basis, retained = rational_basis(x)
            theta, q, pivot = fit(np.asarray(basis, dtype=float), p / p.sum())
            exact_theta = list(map(Fraction, theta.tolist()))
            logits = np.array([float(sum(a*b for a, b in zip(row[1:], exact_theta, strict=True))) for row in basis])
            lo, hi, _ = bounds(x[:, retained], p, theta, q, pivot, True, logits=logits)
        else:
            theta, q, pivot = fit(x, p / p.sum())
            lo, hi, _ = bounds(x, p, theta, q, pivot, i % 64 == 0)
        stored_theta[:len(theta)] = theta
        stored_pivot[:len(pivot)] = pivot
        output.append((tail[i] + total[i]*lo, tail[i] + total[i]*hi))
        certificates.append((stored_theta, q, stored_pivot, special))
    evidence = {n: np.stack(col) for n, col in zip(("theta", "proposal", "pivot", "rescaled"),
                                                    zip(*certificates), strict=True)}
    evidence["kl"] = np.asarray(output)
    return evidence, tail


def run(args):
    raw = read(args.raw)
    old = json.loads(args.reference.read_text())
    if old["hashes"]["raw"] != digest(args.raw) or old["hashes"]["observations"] != digest(args.observations):
        raise ValueError("reference and trajectory differ")
    archive = dict(np.load(args.observations, allow_pickle=False))
    rows = [r for r in raw if r["kind"] == "document"]
    idx = {n: [i for i, row in enumerate(rows) if row["corpus"] == n] for n in ("train", *DOMAINS)}
    train = collect(archive, idx["train"], "late")
    r, uncut = decay(train)
    stats = {d: dict(old["domains"][d]) for d in DOMAINS}
    prices = dict(old["prices"])
    base_names = [f"{mode}{k}" for mode in ("native", "late") for k in range(4, 9)] + ["cal5", "late_odds", "native_odds"]
    cert, params, pack, names, conditional = {}, {}, {}, [], {}
    for case, (b, _) in CASES.items():
        cert[case], conditional[case] = {}, {}
        for domain in DOMAINS:
            docs = idx[domain]
            obs = collect(archive, docs, "late")
            labels = np.concatenate([rows[i]["tokens"][1:] for i in docs])
            target = vectors(rows, docs, "native8")["chosen"]
            native = vectors(rows, docs, f"late{b}")
            base = obs["z"][:, b-4, :, 0]
            ident, _ = measure(base, base, native, obs, labels, target)
            if any(not np.array_equal(ident[n], native[n]) for n in ("kl", "nll", "chosen")):
                raise ValueError("identity correction fails to restore native paid path")
            outputs, coeff = policies(train, obs, case, r)
            if case in params and params[case] != coeff:
                raise ValueError("calibration depends on evaluation corpus")
            params[case] = coeff
            for method, eta in outputs.items():
                n = case + "_" + method
                if n not in names:
                    names.append(n)
                prices[n] = prices["late" + str(b)]
                values, stats[domain][n] = measure(base, eta, native, obs, labels, target)
                if method in ("geometric", "direct", "local"):
                    pack[domain+"_"+n+"_metrics"] = np.column_stack((values["kl"], values["nll"], values["chosen"]))
            mass = archive["late_teacher_mass"][docs].reshape(-1, 32).astype(np.float64)
            outside = archive["late_teacher_out_mass"][docs].ravel().astype(np.float64)
            total = mass.sum(1) / (mass.sum(1) + outside)
            witness, tail = certify(obs, mass, total, native, case, r)
            for name, array in witness.items():
                pack[domain+"_"+case+"_"+name] = array
            lo, hi = witness["kl"].mean(0)
            cert[case][domain] = dict(low=float(lo), high=float(hi), mean_tail=float(tail.mean()),
                                      worst_gap=float(np.diff(witness["kl"], axis=1).max()))
            conditional[case][domain] = (witness["kl"] - tail[:, None]) / total[:, None]
    equality = {d: float(np.abs(conditional["free5"][d] - conditional["paid5"][d]).max()) for d in DOMAINS}
    if max(equality.values()) > 1e-8:
        raise ValueError("the same two budget scores span different conditional models")
    base_names += [n for n in names if n.endswith("_temperature") and not n.startswith("free")]
    common = {n: common_policy(stats, prices, base_names, n) for n in names}
    by_domain = {}
    for d in DOMAINS:
        curve = baseline_curve({n: stats[d][n]["kl"] for n in base_names}, {n: v / 1e9 for n, v in prices.items()})
        def price(quality, planned):
            equivalent = min_cost(max(0., quality), curve)
            return dict(equal_kl_ratio=equivalent / planned, extra_GB_for_1_15=equivalent / 1.15 - planned)
        by_domain[d] = {n: dict(**stats[d][n], **price(stats[d][n]["kl"], prices[n]/1e9)) for n in names}
        for k, (b, _) in CASES.items():
            cert[k][d].update(price(cert[k][d]["low"], prices["late"+str(b)]/1e9))
    with args.witness.open("xb") as f:
        np.savez_compressed(f, **pack)
    if args.witness.stat().st_size > 2 * 2**20:
        raise ValueError("archive limit exceeded")
    return dict(revision=raw[0]["revision"], wiki_revision=raw[0]["wiki_revision"],
            inputs={n: digest(getattr(args, n)) for n in ("raw", "reference", "observations", "protocol", "witness")},
            training_decay=r, unclamped=uncut, coefficients=params, domains=by_domain, common=common,
            oracle=cert, max_conditional_difference=equality)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "observations", "reference", "protocol", "witness"):
        parser.add_argument(field, type=Path)
    print(json.dumps(run(parser.parse_args()), separators=(",", ":"), allow_nan=False))
