"""Test the free first-site gate and the joint oracle for keeping or replacing its value."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from continuation_history_report import factorial
from logit_direction import digest, read
from stable_depth_decisions import DOMAINS, align, corrections, keys, paired_net


def binary_oracle(rows, ix, threshold):
    y = rows["teacher"][ix]
    old_kl, first_kl, old_nll, first_nll = (
        rows[k][ix].astype(np.float64) for k in ("old__kl", "first__kl", "old__nll", "first__nll")
    )
    old_hit = rows["old__top"][ix] == y
    first_hit = rows["first__top"][ix] == y
    repaired = first_hit & ~old_hit
    harmed = old_hit & ~first_hit
    # For a deterministic maximum-hit witness, break ties by KL at each position.
    use_first = repaired | ((old_hit == first_hit) & (first_kl < old_kl))
    result = linprog(
        first_kl - old_kl,
        A_ub=[old_hit.astype(float) - first_hit, first_nll - old_nll],
        b_ub=[old_hit.sum() - threshold["required_matches"], len(y) * threshold["same_cost_reference_nll"] - old_nll.sum()],
        bounds=(0, 1),
        method="highs",
    )
    if not result.success and result.status != 2:
        raise ValueError(result.message)
    best = float(old_kl.mean() + result.fun / len(y)) if result.success else None
    return dict(
        first_repairs=int(repaired.sum()),
        first_harms=int(harmed.sum()),
        max_matches=int((old_hit | first_hit).sum()),
        kl_at_max_matches=float(np.where(use_first, first_kl, old_kl).mean()),
        nll_at_max_matches=float(np.where(use_first, first_nll, old_nll).mean()),
        min_kl=float(np.minimum(old_kl, first_kl).mean()),
        best_kl_with_hit_nll_constraints=best,
        simultaneous_feasible=best is not None and best <= threshold["required_kl"],
    )


def main(args):
    cap = read(args.capture)
    budget = json.loads(args.design.read_text())
    if (cap[-1]["rows_sha"] != digest(args.rows) or cap[0]["hashes"][str(args.protocol)] != digest(args.protocol)
            or json.loads((args.stable.parent/"summary.json").read_text())["hashes"][str(args.stable)] != digest(args.stable)):
        raise ValueError("Unmatched budget, capture or teacher panel")
    rows, stable = np.load(args.rows, allow_pickle=False), np.load(args.stable, allow_pickle=False)
    order = align(stable, keys(rows))
    for a,b in (("teacher","teacher_top"),("target","target")):
        np.testing.assert_array_equal(rows[a], stable[b][order])
    domains = {}
    for d in DOMAINS:
        ix = rows["domain"] == d
        docs, y, labels = (rows[k][ix] for k in ("document","teacher","target"))
        base, other = stable["base"][order[ix]], stable["ind_teacher"][order[ix]]
        threshold = next(r for r in budget["domains"][d]["budget"]["requirements"] if r["side_bytes"] == 0)
        stats = {}
        for a in ("old","first","others","all"):
            top, kl = rows[a+"__top"][ix], rows[a+"__kl"][ix].astype(np.float64)
            z = corrections(top, base, y, other, labels, docs)
            z.update(kl=float(kl.mean()), nll=float(rows[a+"__nll"][ix].mean(dtype=np.float64)),
                     vs_old_kl_ci95=paired_net(kl-rows["old__kl"][ix],docs))
            stats[a] = z
        v = stats["first"]
        gate = (v["kl"] <= threshold["required_kl"] and v["nll"] <= threshold["same_cost_reference_nll"]
                and v["matches"] >= threshold["fixed_policy_integer_matches"])
        factors = factorial(rows, ix, docs, ["old","first","others","all"])
        domains[d] = dict(stats=stats, zero_cost_threshold=threshold, true_first_passes=gate,
                          first_fraction_of_all_value_gain=factors["first_alone"]/factors["joint"],
                          factors=factors, binary_oracle=binary_oracle(rows,ix,threshold))
    print(json.dumps(dict(domains=domains, passes_both=all(v["true_first_passes"] for v in domains.values()),
                         max_value_relative=max(r["value_relative"] for r in cap[1:-1]),
                         baseline_error=max(r["baseline_error"] for r in cap[1:-1]),
                         hashes={str(p): digest(p) for p in (args.capture,args.rows,args.stable,
                                                            args.design,args.protocol,Path(__file__))}),
                     indent=2,allow_nan=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("capture","rows","stable","design","protocol"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
