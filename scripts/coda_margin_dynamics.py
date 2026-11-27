"""Fit and price one-shot depth forecasts using the paid Coda observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, linprog
from scipy.special import logsumexp, xlogy

from logit_direction import digest, read
from source_additivity import min_cost
from completion_frontier import baseline_curve


DOMAINS = ("wiki_test", "pg19")
ARMS = ("anchor", "odds", "attention", "ffn", "permuted", "direct", "fold", "perfect")
COLS = {"odds": (0, 1), "attention": (0, 1, 2, 4), "ffn": (0, 1, 3, 5),
        "permuted": tuple(range(6)), "direct": tuple(range(6))}


def coarse_log_probs(eta):
    scores = np.concatenate((eta, np.zeros((*eta.shape[:-1], 1))), axis=-1)
    return scores - logsumexp(scores, axis=-1, keepdims=True)


def permute(features):
    result = features.copy()
    result[..., 2:] = np.roll(features[..., 2:], 1, axis=-2)
    return result


def design(x):
    return np.concatenate((np.ones((*x.shape[:-1], 1)), x), axis=-1)


def collect(data, docs, mode):
    def field(name):
        return data[mode + "_" + name][docs].astype(np.float64)
    eta = field("eta").transpose(0, 2, 1, 3).reshape(-1, 5, 32)
    components = field("components").transpose(0, 2, 1, 3, 4).reshape(-1, 5, 32, 4)
    z = np.concatenate((eta[..., None], components), axis=-1)
    p = np.column_stack((field("teacher_mass").reshape(-1, 32), field("teacher_out_mass").ravel()))
    if np.max(np.abs(p.sum(1) - 1)) > 1e-5:
        raise ValueError("wrong teacher masses")
    p /= p.sum(1, keepdims=True)
    entropy_term = np.sum(xlogy(p, p), axis=1)
    native_lp = coarse_log_probs(eta[:, 0])
    base_kl = field("base_kl").ravel()
    tail_loss = base_kl - entropy_term + (p * native_lp).sum(1)
    if tail_loss.min() < -2e-5 or np.max(np.abs(np.exp(coarse_log_probs(eta[:, -1])) - p)) > 1e-5:
        raise ValueError("endpoint odds or conditional tail divergence disagree")
    return dict(z=z, p=p, tail=tail_loss, entropy_term=entropy_term, ids=field("ids").reshape(-1, 32).astype(int),
                outside=field("outside").ravel().astype(int), peak=field("outside_max_logcond").ravel(),
                gold_logcond=field("gold_logcond").ravel())


def fit_direct(x, p):
    base = x[:, :, 1]
    def objective(beta):
        lp = coarse_log_probs(base + x @ beta)
        err = np.exp(lp[:, :-1]) - p[:, :-1]
        return -np.sum(p * lp) / len(p), np.einsum("nk,nkj->j", err, x) / len(p)
    opt = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B",
                   bounds=[(-8., 8.)] * x.shape[2], options={"ftol": 1e-15, "gtol": 2e-8, "maxiter": 160})
    value, grad = objective(opt.x)
    gap = np.dot(np.abs(grad), 8 * np.ones_like(grad)) + grad @ opt.x
    if not np.isfinite(value) or gap > .0002:
        raise ValueError(f"direct calibration convex objective gap {gap}")
    return opt.x, max(0., float(gap))


def fit(train):
    z = train["z"]
    x = design(z[:, 0])
    result, parameters = {}, {}
    for name, cols in COLS.items():
        src = permute(x) if name == "permuted" else x
        beta, gap = fit_direct(src[:, :, list(cols)], train["p"])
        coefficient = np.zeros(6)
        coefficient[list(cols)] = beta
        result[name] = coefficient
        parameters[name] = dict(delta=coefficient.tolist(), training_gap=gap)
    lhs = design(z[:, :-1].reshape(-1, 5))
    rhs = z[:, 1:].reshape(-1, 5)
    transform = np.zeros((6, 6))
    transform[0, 0] = 1.
    transform[:, 1:], _, rank, _ = np.linalg.lstsq(lhs, rhs, rcond=1e-11)
    gradient = lhs.T @ (lhs @ transform[:, 1:] - rhs)
    relative = np.linalg.norm(gradient) / (np.linalg.norm(lhs) * np.linalg.norm(rhs))
    coeff = np.linalg.matrix_power(transform, 4)[:, 1]
    rollout = x[:8]
    for _ in range(4):
        rollout = rollout @ transform
    error = np.max(np.abs(rollout[:, :, 1] - x[:8] @ coeff))
    if rank != 6 or relative > 1e-10 or error > 1e-9:
        raise ValueError("wrong finite-horizon map")
    result["fold"] = coeff.copy()
    result["fold"][1] -= 1.
    parameters["fold"] = dict(matrix=transform.tolist(), delta=result["fold"].tolist(),
                              rank=int(rank), normal_relative=float(relative), power_error=float(error))
    return result, parameters


def scores_of(obs, eta, labels, teacher):
    lp = coarse_log_probs(eta)
    kl = obs["tail"] + obs["entropy_term"] - np.sum(obs["p"] * lp, axis=1)
    in_menu = obs["ids"] == labels[:, None]
    gold = np.where(in_menu.any(1), lp[np.arange(len(lp)), in_menu.argmax(1)], lp[:, -1] + obs["gold_logcond"])
    cat = np.column_stack((eta, obs["peak"]))
    ids = np.column_stack((obs["ids"], obs["outside"]))
    chosen = np.min(np.where(cat == cat.max(1, keepdims=True), ids, 65536), axis=1)
    def first(delta):
        return (delta > 0) | ((delta == 0) & (obs["ids"][:, 0] < obs["ids"][:, 1]))
    pair = first(eta[:, 0] - eta[:, 1])
    deep = first(obs["z"][:, -1, 0, 0] - obs["z"][:, -1, 1, 0])
    return dict(kl=kl, nll=-gold, chosen=chosen, pair_fixed=(~pair & ~deep), pair_broken=(~pair & deep),
                pair_needs=~deep, fixed=(chosen == teacher) & (obs["ids"][:, 0] != teacher),
                broken=(chosen != teacher) & (obs["ids"][:, 0] == teacher))


def vectors(rows, documents, name):
    return {k: np.concatenate([np.asarray(rows[d]["native"][name][k]) for d in documents])
            for k in ("kl", "nll", "chosen")}


def metrics(values, teacher):
    return dict(kl=float(values["kl"].mean()), nll=float(values["nll"].mean()),
                matches=int(np.sum(values["chosen"] == teacher)),
                **{k: int(v.sum()) for k, v in values.items() if k in ("pair_fixed", "pair_broken", "pair_needs", "fixed", "broken")})


def common_policy(scores, prices, names, target):
    def quality(n):
        return np.array([value for domain in DOMAINS for value in
                         (scores[domain][n]["kl"], scores[domain][n]["nll"], 1 - scores[domain][n]["matches"] / 512)])
    excess = np.stack([quality(n) - quality(target) for n in names]).T
    costs = np.array([prices[n] / 1e9 for n in names])
    solution = linprog(costs, A_ub=excess, b_ub=np.zeros(6), A_eq=np.ones((1, len(costs))), b_eq=[1],
                       bounds=(0, 1), method="highs")
    if not solution.success:
        if solution.status == 2:
            return dict(feasible=False)
        raise ValueError(solution.message)
    if (excess @ solution.x).max() > 1e-8 or abs(solution.x.sum() - 1) > 1e-8:
        raise ValueError("infeasible comparison mixture")
    dual = max(0., float(np.min(costs + (-solution.ineqlin.marginals) @ excess)))
    if abs(dual - solution.fun) > 1e-6:
        raise ValueError("LP dual and primal differ")
    return dict(feasible=True, mean_GB=float(solution.fun), ratio=float(solution.fun * 1e9 / prices[target]),
                weights={n: float(w) for n, w in zip(names, solution.x, strict=True) if w > 1e-9}, dual_GB=dual)


def oracle(obs, swap):
    x = design(obs["z"][:, 0])
    if swap:
        x = permute(x)
    results = []
    for source, target in zip(x, obs["p"], strict=True):
        base = source[:, 1]
        def objective(b):
            scores = np.append(base + source @ b, 0.)
            lp = scores - np.logaddexp.reduce(scores)
            grad = (np.exp(lp[:-1]) - target[:-1]) @ source
            return -target @ lp, grad
        v = minimize(objective, np.zeros(6), jac=True, method="L-BFGS-B", bounds=[(-8., 8.)] * 6,
                     options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 200, "maxcor": 12})
        ce, g = objective(v.x)
        gap = max(0., float(g @ v.x + 8 * np.abs(g).sum()))
        results.append((ce, gap))
    ce, gap = np.asarray(results).T
    achieved = obs["tail"] + obs["entropy_term"] + ce
    bounded = np.maximum(obs["tail"], achieved - gap)
    return dict(low=float(bounded.mean()), high=float(achieved.mean()), mean_gap=float((achieved - bounded).mean()),
                worst_gap=float((achieved - bounded).max()), per_position=np.column_stack((bounded, achieved)).tolist())


def run(args):
    raw = read(args.raw)
    old = json.loads(args.costs.read_text())
    if (raw[-1].get("observations_sha256") != digest(args.observations) or raw[-1].get("positions") != 2048
            or raw[0]["protocol_sha256"] != digest(args.protocol)):
        raise ValueError("incomplete collection")
    rows = [r for r in raw if r["kind"] == "document"]
    if [r["index"] for r in rows] != list(range(32)):
        raise ValueError("document order changed")
    partitions = {domain: [i for i, r in enumerate(rows) if r["corpus"] == domain] for domain in ("train", *DOMAINS)}
    data = dict(np.load(args.observations, allow_pickle=False))
    costs = old["matrix_bytes"]
    prices = {f: costs[f] for f in ("native4", "native5", "native6", "native7", "native8")}
    prices.update({f"late{d}": prices[f"native{d}"] for d in range(4, 9)})
    prices["cal5"] = prices["late5"] + costs["plain_rank"] - costs["raw4"]
    native_names = list(prices)
    stats = {d: {} for d in DOMAINS}
    raw_stats, parameters, boxes = {}, {}, {}
    for mode in ("native", "late"):
        coefficients, parameters[mode] = fit(collect(data, partitions["train"], mode))
        for tag in ARMS:
            # Only a corrected sublayer read needs another 32 rows of the frozen BF16 output head.
            prices[mode + "_" + tag] = prices["native4"] + (0 if tag in ("anchor", "odds", "perfect") else 32 * 5280 * 2)
        for domain in DOMAINS:
            docs = partitions[domain]
            obs = collect(data, docs, mode)
            x = design(obs["z"][:, 0])
            base = x[:, :, 1]
            target = vectors(rows, docs, "native8")["chosen"]
            labels = np.concatenate([rows[i]["tokens"][1:] for i in docs])
            for n in native_names:
                stats[domain][n] = metrics(vectors(rows, docs, n), target)
            outputs = {"anchor": base, "perfect": obs["z"][:, -1, :, 0]}
            for n, beta in coefficients.items():
                outputs[n] = base + (permute(x) if n == "permuted" else x) @ beta
            for n, eta in outputs.items():
                values = scores_of(obs, eta, labels, target)
                if n == "anchor":
                    baseline = vectors(rows, docs, mode + "4")
                    if (max(np.max(np.abs(baseline[k] - values[k])) for k in ("kl", "nll")) > 2e-5
                            or np.any(baseline["chosen"] != values["chosen"])):
                        raise ValueError("reconstruction of actual four-sweep outputs differs")
                name = mode + "_" + n
                stats[domain][name] = metrics(values, target)
                raw_stats[domain + "_" + name] = {k: v.tolist() for k, v in values.items() if k in ("kl", "chosen", "nll")}
            boxes[domain + "_" + mode] = {n: oracle(obs, n == "permuted") for n in ("physical", "permuted")}
    names = native_names + ["native_odds", "late_odds"]
    compared = {m + "_" + a: common_policy(stats, prices, names, m + "_" + a)
                for m in ("native", "late") for a in ("attention", "ffn", "permuted", "direct", "fold", "perfect")}
    for domain in DOMAINS:
        curve = baseline_curve({n: stats[domain][n]["kl"] for n in names}, {n: v / 1e9 for n, v in prices.items()})
        for mode in ("native", "late"):
            for b in boxes[domain + "_" + mode].values():
                b["max_equal_kl_ratio"] = min_cost(max(0., b["low"]), curve) * 1e9 / prices[mode + "_direct"]
    return dict(revision=raw[0]["revision"], wiki_revision=raw[0]["wiki_revision"],
                hashes={k: digest(getattr(args, k)) for k in ("observations", "raw", "costs", "protocol")},
                prices=prices, coefficients=parameters, domains=stats, matched=compared, boxes=boxes, positions=raw_stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("observations", "raw", "costs", "protocol"):
        p.add_argument(field, type=Path)
    print(json.dumps(run(p.parse_args()), separators=(",", ":"), allow_nan=False))
