"""Select equally many prompt blocks at exactly the same causal attention cost."""

from itertools import combinations

import numpy as np


def matched(scores, reference):
    scores = np.asarray(scores, dtype=np.float64)
    ref = np.array(reference, dtype=np.int64)
    size = len(scores)
    if (not np.isfinite(scores).all() or len(ref) < 3 or len(ref) >= size
            or ref[0] != 0 or ref[-1] != size-1 or not np.all(np.diff(ref) > 0)):
        raise ValueError("invalid block costs or reference addresses")
    interior = np.arange(1, size-1)
    count, target = len(ref)-2, int(ref[1:-1].sum())
    best, objective = ref[1:-1], float(scores[ref[1:-1]].sum())
    upper = float("inf")
    width = 2*(float(np.ptp(scores[interior]))+1)
    lo, hi = -width, width
    visited = set()
    for _ in range(54):
        price = (lo+hi)/2
        net = scores[interior]-price*interior
        order = np.lexsort((interior, -net))[:count]
        chosen = np.sort(interior[order])
        gap = target-int(chosen.sum())
        upper = min(upper, float(net[order].sum()+price*target))
        identity = chosen.tobytes()
        if identity not in visited:
            visited.add(identity)
            proposal = chosen
            if gap:
                # One address exchange restores the exact integer cost if available.
                admitted = chosen+gap
                valid = (admitted>0) & (admitted<size-1) & ~np.isin(admitted, chosen)
                if valid.any():
                    out, new = chosen[valid], admitted[valid]
                    pick = np.argmax(scores[new]-scores[out])
                    proposal = np.sort(np.append(chosen[chosen != out[pick]], new[pick]))
                else:
                    proposal = None
            if proposal is not None:
                value = float(scores[proposal].sum())
                if value > objective:
                    best, objective = proposal, value
        if not gap:
            break
        if gap < 0:
            lo = price
        else:
            hi = price
    chosen = [0, *best.tolist(), size-1]
    if sum(chosen) != sum(reference) or upper+1e-7 < objective:
        raise ValueError("inconsistent integer budget or dual bound")
    return chosen, dict(interior_mass=objective, interior_mass_upper=upper)


def causal_pairs(blocks, width):
    return sum(blocks)*width**2+len(blocks)*width*(width+1)//2


def check():
    rng = np.random.default_rng(84001)
    for _ in range(30):
        scores = rng.random(15)
        ref = [0, *sorted(rng.choice(np.arange(1, 14), 5, replace=False).tolist()), 14]
        selected, info = matched(scores, ref)
        feasible = [sum(scores[list(x)]) for x in combinations(range(1, 14), 5)
                    if sum(x)==sum(ref[1:-1])]
        exact = max(feasible)
        if not (info["interior_mass"] <= exact+1e-10 <= info["interior_mass_upper"]+2e-10):
            raise ValueError("relaxed mass bound differs from exhaustive enumeration")
        if causal_pairs(selected, 4) != sum(p+1 for b in ref for p in range(4*b, 4*b+4)):
            raise ValueError("selected causal work differs")


if __name__ == "__main__":
    check()
