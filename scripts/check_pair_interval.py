"""Numerical check of the final Huginn block's pairwise decision in real arithmetic."""

import json
import math
import random


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def silu(x):
    return x / (1 + math.exp(-x))


def norm(x, gain):
    scale = 1 / math.sqrt(dot(x, x) / len(x) + 1e-6)
    return [v * g * scale for v, g in zip(x, gain, strict=True)], scale


def check():
    rng = random.Random(117)
    width, neurons, trials = 11, 17, 120
    def vector(n):
        return [rng.uniform(-1, 1) for _ in range(n)]
    largest_error = 0.0
    checked = 0
    for i in range(trials):
        gate, up, down = ([vector(width) for _ in range(neurons)] for _ in range(3))
        g3, g4, gf, wa, wb, old = (vector(width) for _ in range(6))
        if i % 6 == 0:
            wb = wa.copy()  # exact tie
        size = (0.0, 1e-6, 0.03, 0.5)[i % 4]
        r = [a + size * b for a, b in zip(old, vector(width))]
        x0, _ = norm(old, g3)
        x, _ = norm(r, g3)
        displacement = math.dist(x0, x)
        gates0, up0 = [dot(w, x0) for w in gate], [dot(w, x0) for w in up]
        a0 = [silu(g) * u for g, u in zip(gates0, up0)]
        a = [silu(dot(wg, x)) * dot(wu, x) for wg, wu in zip(gate, up)]

        u = [value + dot(column, a) for value, column in zip(r, zip(*down))]
        n4, scale4 = norm(u, g4)
        final, scale_f = norm(n4, gf)
        native_margin = dot(wa, final) - dot(wb, final)

        v = [(left - right) * gain * end for left, right, gain, end in zip(wa, wb, g4, gf)]
        b = [dot(v, column) for column in down]
        exact = dot(v, r) + dot(b, a)
        error = abs(native_margin - scale4 * scale_f * exact)
        largest_error = max(largest_error, error)
        if error > 1e-11 * (1 + abs(native_margin)):
            raise ValueError("pair disagrees with the ordinary head")

        # Bound each unevaluated activation change with only the old gates,
        # precomputed row norms, and the distance between the two actual new/old inputs.
        bounds = []
        for j in range(neurons):
            dg = math.sqrt(dot(gate[j], gate[j])) * displacement
            du = math.sqrt(dot(up[j], up[j])) * displacement
            bounds.append(abs(b[j]) * (2 * dg * abs(up0[j]) + (abs(silu(gates0[j])) + 2 * dg) * du))
        order = list(range(neurons))
        rng.shuffle(order)
        approx = dot(v, r) + dot(b, a0)
        for count in range(neurons + 1):
            radius = math.fsum(bounds[j] for j in order[count:])
            if abs(exact - approx) > radius + 1e-11 * (1 + abs(exact)):
                raise ValueError("full score outside partial-sum interval")
            if abs(approx) > radius + 1e-11 and (approx > 0) != (native_margin > 0):
                raise ValueError("certified a different winner")
            checked += 1
            if count < neurons:
                j = order[count]
                approx += b[j] * (a[j] - a0[j])
    return {"seed": 117, "width": width, "neurons": neurons, "trials": trials,
            "checked_subset_prefixes": checked, "max_abs_native_score_error": largest_error}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
