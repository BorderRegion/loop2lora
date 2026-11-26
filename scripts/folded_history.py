"""Float64 verification of a causal, depth-stacked value read for a linear latent surrogate."""

import json
import random


def matvec(a, x):
    return [sum(v*w for v, w in zip(row, x)) for row in a]


def matmul(a, b):
    return [matvec(list(zip(*b)), row) for row in a]


def add(*xs):
    return [sum(c) for c in zip(*xs)]


def sequence_reference(p, a, b, bias, initial, k):
    values = [initial]
    for _ in range(k):
        previous = values[-1]
        next_values = []
        for i, weights in enumerate(p):
            gathered = [sum(weights[j]*previous[j][c] for j in range(i+1)) for c in range(len(a))]
            next_values.append(add(matvec(a, previous[i]), matvec(b, gathered), bias[i]))
        values.append(next_values)
    return [[layer[i] for layer in values] for i in range(len(p))]


def token_closed(p, a, b, bias, initial, k):
    r = len(a)
    committed = []
    for i, weights in enumerate(p):
        # One visit to each historical token gathers every affordable value in this segment.
        pooled = [[0.]*r for _ in range(k)]
        for j in range(i):
            for m in range(k):
                for c in range(r):
                    pooled[m][c] += weights[j]*committed[j][m][c]
        d = [[a[u][v]+weights[i]*b[u][v] for v in range(r)] for u in range(r)]
        powers = [[[float(u==v) for v in range(r)] for u in range(r)]]
        for _ in range(k):
            powers.append(matmul(powers[-1], d))
        forcing = [add(bias[i], matvec(b, value)) for value in pooled]
        states = [initial[i]]
        for s in range(1, k+1):
            contributions = [matvec(powers[s-1-m], forcing[m]) for m in range(s)]
            states.append(add(matvec(powers[s], initial[i]), *contributions))
        committed.append(states)
    return committed


def error(x, y):
    return max(abs(a-b) for ix, iy in zip(x,y) for mx, my in zip(ix, iy) for a,b in zip(mx,my))


def main():
    rng = random.Random(26112617)
    n, r = 32, 6
    a, b = [[[rng.uniform(-.35,.35) for _ in range(r)] for _ in range(r)] for _ in range(2)]
    bias, initial = [[[rng.uniform(-1,1) for _ in range(r)] for _ in range(n)] for _ in range(2)]
    p = []
    for i in range(n):
        row = [rng.uniform(.01,1.) for _ in range(i+1)]
        p.append([w/sum(row) for w in row])
    errors = {}
    for k in (2,4,8):
        ref = sequence_reference(p,a,b,bias,initial,k)
        out = token_closed(p,a,b,bias,initial,k)
        errors[k] = error(ref,out)
        changed = initial[:-1]+[[2.]*r]
        causality = error(out[:-1], token_closed(p,a,b,bias,changed,k)[:-1])
        if errors[k] > 1e-12 or causality != 0.:
            raise ValueError("depth-fold or causal-prefix mismatch")
    chain = token_closed([[1.],[1.,0.],[0.,1.,0.]], [[0.]], [[1.]], [[0.]]*3, [[1.],[0.],[0.]], 2)
    trace = [v[0] for v in chain[2]]
    if trace != [0.,0.,1.]:
        raise ValueError("two-hop information did not reach the third token")
    print(json.dumps(dict(dtype="float64", positions=n, test_rank=r, max_absolute_error=errors,
                          future_perturbation_prefix_change=causality, third_token_two_hop=trace,
                          example_rank=32, example_horizon=4, low_value_bytes_per_token=4*32*2,
                          original_four_round_KV_bytes_per_token=4*4*21120), indent=2))


if __name__ == "__main__":
    main()
