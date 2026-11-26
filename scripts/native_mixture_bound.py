"""Price perfect per-position selection over the measured fixed trajectory tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron

from candidate_margins_report import read


KEYS = ("token_kl_bf", "token_kl_q", "token_nll")
NATIVE = ["q11", "q12", "q14", "q15", "q16"]
OBSERVED = ["level", "tangent", "age", "distance", "wide_distance", "sketch_absolute", "sketch_delta"]


def solve(data, cost, names, target, *, keys=KEYS, limit=None, record_plan=False):
    loss = np.stack([data[n] for n in names], axis=1)
    prices = np.array([cost[n]/1e9 for n in names])
    positions, actions, _ = loss.shape
    # Center each constraint on the native result for the same position or document.
    delta = loss - data[target][:, None, :]
    limit = np.array([0., 0., .03]) if limit is None else np.asarray(limit)
    if len(keys) != len(limit) or delta.shape[-1] != len(keys):
        raise ValueError("quality constraints do not match the observations")
    answer = linprog(np.tile(prices, positions)/positions, A_ub=csr_matrix(delta.reshape(-1, len(keys)).T/positions),
                     b_ub=limit, A_eq=kron(eye(positions), np.ones((1,actions)), format="csr"),
                     b_eq=np.ones(positions), bounds=(0, None), method="highs")
    if not answer.success:
        raise ValueError(answer.message)
    weights = answer.x.reshape(positions, actions)
    relative = (delta * weights[:, :, None]).sum(axis=1).mean(axis=0)
    multipliers = -answer.ineqlin.marginals
    lower = (prices[None, :]+(delta*multipliers).sum(-1)).min(axis=1).mean() - limit @ multipliers
    primal = (weights*prices).sum(axis=1).mean()
    if (np.abs(weights.sum(axis=1)-1).max() > 1e-7 or weights.min() < -1e-8
            or (relative-limit).max() > 1e-7 or multipliers.min() < -1e-8 or abs(primal-lower) > 1e-6):
        raise ValueError("primal feasibility or dual bound failed")
    result = dict(mean_GB=primal, dual_lower_GB=lower, dual_gap_GB=primal-lower,
                  price_multipliers=multipliers.tolist(), quality_change=dict(zip(keys, relative.tolist())),
                  shares=dict(zip(names, weights.mean(axis=0).tolist())),
                  fractional_positions=int(((weights>1e-7).sum(axis=1)>1).sum()))
    if record_plan:
        result["plan"] = [
            {name: float(weight) for name, weight in zip(names, row, strict=True) if weight > 1e-12}
            for row in weights
        ]
    return result


def report(root):
    sources = ["117/summary.json", "120/trajectory.jsonl", "120/summary.json", "121/trajectories.jsonl", "121/summary.json"]
    ledger = json.loads((root/sources[0]).read_text())["matrix_budget"]
    previous, later = read(root/sources[1]), read(root/sources[3])
    budget = json.loads((root/sources[2]).read_text())["candidate_matrix_bytes"]
    charge = json.loads((root/sources[4]).read_text())["routing_matrix_budget"]
    costs = {n:ledger["prelude_bytes"]+ledger["coda_and_head_bytes"]+int(n[1:])*ledger["packed_core_with_adapter_bytes"]
             for n in NATIVE}
    costs.update({n:budget+charge.get(n, {}).get("extra_bytes", 0) for n in OBSERVED+["true_delta"]})
    arms = {}
    for log in (previous, later):
        if log[-1]["kind"]!="complete" or log[-1]["documents"]!=16:
            raise ValueError("incomplete input")
        docs = {(r["corpus"],r["i"]):r["token_sha256"] for r in log if r["kind"]=="document"}
        if log is previous:
            first = docs
        elif docs != first:
            raise ValueError("different token windows")
        for r in log:
            if r["kind"] != "arm" or r["arm"] not in costs:
                continue
            k = (r["corpus"], r["i"], r["arm"])
            v = np.stack([r[f] for f in KEYS], axis=1)
            if v.shape != (128,3) or (k in arms and not np.allclose(arms[k], v, atol=1e-6, rtol=0)):
                raise ValueError("different per-token native or repeated control")
            arms[k] = v
    result = {}
    small = True
    for corpus in ("wiki_test","pg19"):
        data = {n:np.concatenate([arms[corpus,i,n] for i in range(8)], axis=0) for n in costs}
        levels = {}
        for target in ("q14", "q15"):
            native = solve(data, costs, NATIVE, target)
            observed = solve(data, costs, NATIVE+OBSERVED, target)
            privileged = solve(data, costs, NATIVE+OBSERVED+["true_delta"], target)
            if not privileged["mean_GB"] <= observed["mean_GB"]+1e-7 <= native["mean_GB"]+2e-7:
                raise ValueError("wider action set increased optimum")
            increment = native["mean_GB"]/observed["mean_GB"]
            small = small and increment < 1.05
            levels[target] = dict(native_only=native, with_observed=observed, with_privileged=privileged,
                                  fixed_to_native=costs[target]/1e9/native["mean_GB"],
                                  native_to_observed=increment, fixed_to_observed=costs[target]/1e9/observed["mean_GB"],
                                  native_to_privileged=native["mean_GB"]/privileged["mean_GB"])
        result[corpus] = levels
    return dict(scipy=scipy.__version__, numpy=np.__version__,
                inputs_sha256={s:hashlib.sha256((root/s).read_bytes()).hexdigest() for s in sources},
                costs_bytes=costs, targets=dict(kl_bf_slack=0, kl_q_slack=0, nll_slack=.03),
                corpora=result, below_five_percent_all=bool(small))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(json.dumps(report(p.parse_args().evidence), indent=2, allow_nan=False))
