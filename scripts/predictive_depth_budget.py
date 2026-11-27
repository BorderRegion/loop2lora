"""Measure transferable per-prefix depth and derive the price of reproducing a true continuation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from coarse_step_report import SHIFTS, legacy_controls, price_at
from logit_direction import digest
from source_additivity import affordable_kl, min_cost
from stable_depth_decisions import DOMAINS, paired_net


def future_depth(rows, mask, common):
    losses = np.stack([np.column_stack([rows[f"shift_{4+j}_{s}"][mask] for s in SHIFTS])
                       for j in (0, 1, 2, 4)]).astype(np.float64)
    docs = rows["document"][mask]
    by_row = np.arange(len(docs))
    anchor = losses[0].argmin(1)
    whole = losses[1:].mean(0).argmin(1)
    result, records, passed = {}, {}, []
    for k, j in enumerate((1, 2, 4), 1):
        loss = losses[k]
        best = int(loss.mean(0).argmin())
        floor = loss.min(1)
        score = loss[by_row, anchor]
        shuffled = np.empty(len(docs))
        for doc in np.unique(docs):
            group = docs == doc
            count = np.bincount(anchor[group], minlength=len(SHIFTS))
            shuffled[group] = loss[group] @ (count / count.sum())
        fixed = loss[:, best]
        advantage = float((fixed - score).mean() / (fixed - floor).mean())
        passed.append(advantage >= .25)
        result[j] = dict(validation_fixed=float(loss[:, SHIFTS.index(common)].mean()),
                         best_fixed=float(fixed.mean()), best_fixed_shift=SHIFTS[best],
                         permuted_in_doc=float(shuffled.mean()), anchor_oracle=float(score.mean()),
                         oracle_each=float(floor.mean()), oracle_shared=float(loss[by_row, whole].mean()),
                         retained_vs_best_fixed=advantage,
                         anchor_minus_fixed_ci95=paired_net(score - fixed, docs),
                         anchor_minus_permutation_ci95=paired_net(score - shuffled, docs))
        records[f"best_after_{j}"] = np.take(SHIFTS, loss.argmin(1)).astype(np.int8)
        records[f"anchor_kl_after_{j}"] = score.astype(np.float32)
    records.update(anchor=np.take(SHIFTS, anchor).astype(np.int8), joint=np.take(SHIFTS, whole).astype(np.int8))
    return result, records, all(passed)


def distinct_prices(points):
    best = {}
    for cost, quality in points:
        best[cost] = min(best.get(cost, float("inf")), quality)
    return sorted(best.items())


def verify_prices(points, target, equivalent, requirements, field):
    c, y = np.array(points).T
    c = c / 1e9
    equality = dict(A_eq=np.ones((1, len(c))), b_eq=[1.], bounds=(0., None), method="highs")
    least = linprog(c, A_ub=[y], b_ub=[target], **equality)
    if not least.success or abs(least.fun - equivalent / 1e9) > 1e-7:
        raise ValueError("Minimum cost differs from independent mixture LP")
    for row in requirements:
        best = linprog(y, A_ub=[c], b_ub=[row["comparison_budget"] / 1e9], **equality)
        if not best.success or abs(best.fun - field(row)) > 1e-7:
            raise ValueError("Required quality differs from independent mixture LP")


def design_budget(d, reports, measured):
    prices = reports[183]["prices"]
    controls = legacy_controls(reports, d)
    n = measured["n"]
    for arm, v in measured["stats"].items():
        depth = arm.split("_")[-1]
        controls[arm] = (prices["q4_" + depth], v["kl"], v["nll"], v["matches"])
    kl = distinct_prices([(v[0], v[1]) for v in controls.values()])
    hit_points = [(v[0], 1 - v[3] / n) for v in controls.values()]
    hit_points += [(v["price"], 1 - v["actual_hits"] / n) for v in reports[191]["domains"][d]["sources"].values()]
    error = distinct_prices(hit_points)
    base, goal = (measured["stats"][arm] for arm in ("M_phase_4", "M4U_6"))
    b = prices["q4_4"]
    equivalent_kl = min_cost(goal["kl"], kl)
    equivalent_top = min_cost(1 - goal["matches"] / n, error)
    side_limit = min(equivalent_kl, equivalent_top) / 1.15 - b
    scans = reports[183]["layout"]["scans"]
    budgets = [0, 64_000_000, 192_000_000, scans["1"], scans["2"], side_limit, scans["3"], scans["4"]]
    requirements = []
    for side in sorted(set(budgets)):
        price = b + side
        k = affordable_kl(1.15 * price, kl)
        hits = n * (1 - affordable_kl(1.15 * price, error))
        text = price_at(price, controls)["nll"]
        fractions = [(base["kl"] - k) / (base["kl"] - goal["kl"]),
                     (hits - base["matches"]) / (goal["matches"] - base["matches"]),
                     (base["nll"] - text) / (base["nll"] - goal["nll"])]
        requirements.append(dict(side_bytes=side, comparison_budget=1.15 * price, required_kl=k, required_matches=hits,
                                 fixed_policy_integer_matches=int(np.ceil(hits - 1e-8)),
                                 same_cost_reference_nll=text, kl_hit_nll_recovery=fractions,
                                 minimum_common_fraction=max(0., max(fractions))))
    verify_prices(kl, goal["kl"], equivalent_kl, requirements, lambda row: row["required_kl"])
    verify_prices(error, 1 - goal["matches"] / n, equivalent_top, requirements, lambda row: 1 - row["required_matches"] / n)
    return dict(base_bytes=b, true_six_bytes=prices["q4_6"], equivalent_kl_bytes=equivalent_kl,
                equivalent_hit_bytes=equivalent_top, max_side_bytes_for_same_kl_and_hits=side_limit,
                at_one_full_scan_ratio=min(equivalent_kl, equivalent_top) / (b + scans["4"]),
                independent_linear_programs=2 * (1 + len(requirements)), requirements=requirements)


def main(args):
    paths = {n: args.evidence / str(n) / "summary.json" for n in (183, 185, 186, 188, 189, 190, 191, 193)}
    reports = {n: json.loads(p.read_text()) for n, p in paths.items()}
    recent = reports[193]
    if (recent["hashes"][str(args.rows)] != digest(args.rows) or
            any(recent["hashes"][str(p)] != digest(p) for n, p in paths.items() if n != 193)):
        raise ValueError("Inputs differ from the continuation report")
    rows = np.load(args.rows, allow_pickle=False)
    details = []
    result = {}
    for d in DOMAINS:
        group = rows["domain"] == d
        curve, rec, passed = future_depth(rows, group, recent["common_shift"])
        rec.update({key: rows[key][group] for key in ("domain", "document", "position")})
        details.append(rec)
        result[d] = dict(future=curve, phase_gate=passed, budget=design_budget(d, reports, recent["domains"][d]))
    with args.output.open("xb") as f:
        np.savez_compressed(f, **{k: np.concatenate([r[k] for r in details]) for k in details[0]})
    print(json.dumps(dict(domains=result, both_phase_gates=all(v["phase_gate"] for v in result.values()),
                         max_joint_side_bytes=min(v["budget"]["max_side_bytes_for_same_kl_and_hits"] for v in result.values()),
                         hashes={str(p): digest(p) for p in (*paths.values(), args.rows, args.output, args.protocol, Path(__file__))}),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rows", "evidence", "protocol", "output"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
