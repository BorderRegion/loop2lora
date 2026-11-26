"""Full-vocabulary argmax reachability when a second score vector has sparse support."""

from fractions import Fraction
from math import gcd

import numpy as np

from logit_direction import integer_scores


def outside_envelope(old, now, support):
    # Outside the support every word is a line in one real step coefficient.
    initial, level = integer_scores(old, now)
    slope = level - initial
    mask = np.ones(len(level), dtype=bool)
    mask[support] = False
    ids = np.flatnonzero(mask)
    if not len(ids):
        return []
    order = ids[np.lexsort((ids, -level[ids], slope[ids]))]
    distinct = np.r_[True, slope[order[1:]] != slope[order[:-1]]]
    hull = []
    for word in order[distinct]:
        x, y = int(slope[word]), int(level[word])
        while len(hull) >= 2:
            x0, y0, _ = hull[-2]
            x1, y1, _ = hull[-1]
            # Retain all lines meeting on the envelope, including point-only ties.
            if (y1 - y) * (x1 - x0) >= (y0 - y1) * (x - x1):
                break
            hull.pop()
        hull.append((x, y, int(word)))
    return [w for _, _, w in hull]


def constraints(words, old, now, direction, target):
    n = len(words)
    before, after = integer_scores(np.r_[old, direction], np.r_[now, np.zeros(n)])
    level, slope, g = after[:n], after[:n] - before[:n], before[n:]
    pos = int(np.flatnonzero(words == target).item())
    return {int(i): (int(x), int(y), int(z), int(i) < target)
            for i, x, y, z in zip(words, slope - slope[pos], g - g[pos], level[pos] - level)
            if i != target}


def combine(left, left_weight, right, right_weight):
    total = {}
    for terms, weight in ((left, left_weight), (right, right_weight)):
        for word, coefficient in terms:
            total[word] = total.get(word, 0) + weight * coefficient
    common = gcd(*total.values())
    return tuple((i, v // common) for i, v in sorted(total.items()))


class Bounds:
    """Maintain lower and upper bounds on one number, including strict edges."""

    def __init__(self):
        self.low = None
        self.high = None

    def add(self, a, c, strict, terms):
        if a == 0:
            return terms if c < 0 or (strict and c == 0) else None
        if a < 0:
            low = self.low
            # Both slopes are negative; their product is positive.
            if low is None or c * low[0] > low[1] * a or (strict and c * low[0] == low[1] * a):
                self.low = a, c, strict, terms
        else:
            high = self.high
            if high is None or c * high[0] < high[1] * a or (strict and c * high[0] == high[1] * a):
                self.high = a, c, strict, terms
        if self.low is not None and self.high is not None:
            a1, c1, open1, terms1 = self.low
            a2, c2, open2, terms2 = self.high
            rhs = a2 * c1 - a1 * c2
            if rhs < 0 or (rhs == 0 and (open1 or open2)):
                return combine(terms1, a2, terms2, -a1)
        return None

    def point(self):
        low = Fraction(self.low[1], self.low[0]) if self.low is not None else None
        high = Fraction(self.high[1], self.high[0]) if self.high is not None else None
        if ((low is None or low < 0 or (low == 0 and not self.low[2]))
                and (high is None or high > 0 or (high == 0 and not self.high[2]))):
            return Fraction(0)
        if low is None:
            return high - 1
        if high is None:
            return low + 1
        return (low + high) / 2


def plane(rows):
    # Each row means A*a + B*b <= C (strict for an earlier vocabulary ID).
    bounds, lower, upper = Bounds(), [], []
    for i, (a, b, c, strict) in rows.items():
        if b == 0:
            proof = bounds.add(a, c, strict, ((i, 1),))
            if proof:
                return None, proof
        else:
            (lower if b < 0 else upper).append((i, a, b, c, strict))
    for i, a1, b1, c1, strict1 in lower:
        for j, a2, b2, c2, strict2 in upper:
            proof = bounds.add(b2 * a1 - b1 * a2, b2 * c1 - b1 * c2, strict1 or strict2,
                               ((i, b2), (j, -b1)))
            if proof:
                return None, proof
    x = bounds.point()
    vertical = Bounds()
    for i, (a, b, c, strict) in rows.items():
        if vertical.add(b * x.denominator, c * x.denominator - a * x.numerator, strict, ((i, 1),)):
            raise ArithmeticError("elimination admitted an empty vertical section")
    return (x, vertical.point()), None


def audit(rows, point, proof):
    if point is None:
        if not proof or any(w <= 0 for _, w in proof):
            raise ValueError("missing nonnegative certificate")
        a, b, c = (sum(w * rows[i][k] for i, w in proof) for k in range(3))
        if a or b or c > 0 or (c == 0 and not any(rows[i][3] for i, _ in proof)):
            raise ValueError("infeasibility certificate does not sum to a contradiction")
    else:
        x, y = point
        ax, by, den = x.numerator * y.denominator, y.numerator * x.denominator, x.denominator * y.denominator
        for a, b, c, strict in rows.values():
            slack = den * c - a * ax - b * by
            if slack < 0 or (strict and not slack):
                raise ValueError("feasible rational point lost a comparison")


def check():
    from scipy.optimize import linprog
    rng = np.random.default_rng(125076)
    solvable = 0
    for sample in range(120):
        n = 12
        old, now = rng.integers(-3, 4, (2, n))
        support = rng.choice(n, 4, replace=False)
        g = np.zeros(n)
        g[support] = rng.integers(-3, 4, 4)
        envelope = outside_envelope(old, now, support)
        for target in range(n):
            ids = np.unique(np.r_[support, envelope, target]).astype(int)
            rows = constraints(ids, old[ids], now[ids], g[ids], target)
            all_rows = constraints(np.arange(n), old, now, g, target)
            point, proof = plane(rows)
            # Test the reduced solution/proof on every original vocabulary row.
            # Full and reduced dyadic grids can differ by a positive global factor.
            audit(all_rows, point, proof)
            matrix = np.array([(a, b, int(strict)) for a, b, c, strict in all_rows.values()])
            bounds = [c for a, b, c, strict in all_rows.values()]
            lp = linprog([0, 0, -1], A_ub=matrix, b_ub=bounds,
                         bounds=[(None, None), (None, None), (0, 1)], method="highs")
            if (point is not None) != (lp.success and lp.x[2] > 1e-8):
                raise ValueError(f"independent full LP disagrees in case {sample}, word {target}")
            solvable += point is not None
    print(f"1440 unrestricted planes checked against full-vocabulary LPs, {solvable} feasible")


if __name__ == "__main__":
    check()
