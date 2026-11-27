"""Maximize cheap selections at fixed eight-loop quality, with a verifiable dual bound."""

import argparse
from fractions import Fraction
import json
from math import floor
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from logit_direction import digest
from stable_depth_decisions import DOMAINS


def kl_only(delta):
    ordered = np.sort(delta)
    nonpositive = ordered <= 0
    count = int(nonpositive.sum())
    credit = -ordered[nonpositive].sum()
    for increase in ordered[~nonpositive]:
        if increase > credit:
            return float(count + credit/increase)
        credit -= increase
        count += 1
    return float(count)


def dual_certificate(A, multipliers):
    """Use the input floats' exact rational values for a box-constrained upper bound."""
    weights = [Fraction.from_float(max(0., float(x))) for x in multipliers]
    upper = Fraction(0)
    for column in A.T:
        penalty = sum(w * Fraction.from_float(float(a)) for w, a in zip(weights, column))
        upper += max(Fraction(0), 1-penalty)
    return upper


def solve(rows, ix, cheap, cheaper_cost, full_cost):
    n = int(ix.sum())
    teacher = rows["teacher_top"][ix]
    full_hit = rows["native8__top"][ix] == teacher
    cheap_hit = rows[cheap+"__top"][ix] == teacher
    def values(arm, field):
        return rows[arm+"__"+field][ix].astype(np.float64)
    A = np.stack((values(cheap,"kl")-values("native8","kl"),
                  values(cheap,"nll")-values("native8","nll"),
                  full_hit.astype(float)-cheap_hit))
    count = np.ones(n)
    rhs = np.zeros(3)
    hit_min_full = max(0, int(full_hit.sum())-int(cheap_hit.sum()))
    kl_max_cheap = kl_only(A[0])
    kl_lp = linprog(-count,A_ub=A[:1],b_ub=rhs[:1],bounds=(0,1),method="highs")
    if not kl_lp.success or abs(kl_lp.fun+kl_max_cheap)>1e-6:
        raise ValueError("Sorted KL bound and independent solver disagree")
    lp = linprog(-count,A_ub=A,b_ub=rhs,bounds=(0,1),method="highs")
    if not lp.success or (A @ lp.x).max() > 1e-7:
        raise ValueError("Joint relaxation did not yield a feasible optimum")
    multipliers = np.maximum(0., -lp.ineqlin.marginals)
    certificate = dual_certificate(A,multipliers)
    if abs(float(certificate)+lp.fun) > 1e-5:
        raise ValueError("Primal solution does not attain the certified upper bound")
    ip = milp(-count,integrality=np.ones(n),constraints=LinearConstraint(A,-np.inf,rhs),
              bounds=Bounds(0,1),options={"time_limit":4,"mip_rel_gap":0})
    allowed = (A<=0).all(axis=0)
    if ip.x is not None:
        solver_policy = np.rint(ip.x).astype(bool)
        if (A @ solver_policy <= 0).all() and solver_policy.sum() >= allowed.sum():
            allowed = solver_policy
    if (A @ allowed > 0).any() or allowed.sum() > floor(certificate):
        raise ValueError("Uncertified deterministic choice")
    def cost(cheap_count):
        return full_cost - (full_cost-cheaper_cost)*cheap_count/n
    best_integer = int(allowed.sum())
    n_upper = floor(certificate)
    result = dict(n=n, high_matches=int(full_hit.sum()), cheap_matches=int(cheap_hit.sum()),
                  high_only=int((full_hit & ~cheap_hit).sum()), cheap_only=int((cheap_hit & ~full_hit).sum()),
                  min_full_hits_only=hit_min_full, hit_only_speed_ceiling=full_cost/cost(n-hit_min_full),
                  max_cheap_kl_only=kl_max_cheap, kl_only_speed_ceiling=full_cost/cost(kl_max_cheap),
                  max_cheap_joint_relaxed=-float(lp.fun), dual_multipliers=multipliers.tolist(),
                  certified_cheap_upper_numerator=str(certificate.numerator),
                  certified_cheap_upper_denominator=str(certificate.denominator),
                  certified_integer_upper=n_upper, achieved_integer_cheap=best_integer,
                  achieved_integer_full=n-best_integer, integer_optimal_proved=(best_integer==n_upper),
                  solver_status=int(ip.status), quality_sum_deltas=(A @ allowed).tolist(),
                  integer_mean_cost=cost(best_integer), integer_lower_cost_bound=cost(n_upper),
                  relaxed_speed_ceiling=full_cost/cost(float(certificate)),
                  integer_speed=full_cost/cost(best_integer), integer_speed_ceiling=full_cost/cost(n_upper))
    return result, allowed.astype(np.uint8), lp.x


def main(args):
    start = perf_counter()
    source = json.loads(args.summary.read_text())
    if source["hashes"][str(args.rows)] != digest(args.rows):
        raise ValueError("Panel has changed")
    costs = source["costs"]
    rows = np.load(args.rows, allow_pickle=False)
    policies = {k:rows[k] for k in ("domain","document","position")}
    results = {}
    for d in DOMAINS:
        ix = rows["domain"]==d
        results[d] = {}
        for a in ("block8","native6"):
            bound, integer, relaxation = solve(rows,ix,a,costs[a],costs["native8"])
            results[d][a] = bound
            for suffix, policy in (("cheap", integer),("relaxation",relaxation)):
                key = a+"__"+suffix
                if key not in policies:
                    policies[key] = np.empty(len(ix),dtype=policy.dtype)
                policies[key][ix] = policy
        results[d]["vs_native_six_or_eight_upper"] = (results[d]["native6"]["integer_mean_cost"]
                                                       /results[d]["block8"]["integer_lower_cost_bound"])
    with args.witness.open("xb") as dest:
        np.savez_compressed(dest, **policies)
    print(json.dumps(dict(domains=results, costs={k:costs[k] for k in ("block8","native6","native8")},
                          scipy=scipy.__version__, within_gate=all(r["vs_native_six_or_eight_upper"]>=1.15 for r in results.values()),
                          hashes={str(p):digest(p) for p in (args.rows,args.summary,args.protocol,args.witness,Path(__file__))}),
                     indent=2, allow_nan=False))
    if perf_counter()-start > 30:
        raise TimeoutError("CPU budget exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rows","summary","protocol","witness"):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
