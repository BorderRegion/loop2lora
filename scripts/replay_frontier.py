"""Shortest paths over completed prefixes and convexification of the per-document resource budgets."""

from itertools import combinations

import numpy as np

from source_additivity import affordable_kl, min_cost


def prefix_path(prefix, events):
    completed = 0
    prediction = []
    for t in range(prefix.shape[1]):
        if t in events:
            completed = t + 1
        prediction.append(prefix[completed, t])
    return np.asarray(prediction)


def prefix_optima(prefix):
    # State s says the first s tokens have their full history. A terminal partial interval needs no flush.
    size = prefix.shape[1]
    costs = prefix[:, :, 0]
    cumulative = np.pad(np.cumsum(costs, axis=1), ((0,0),(1,0)))
    edge = np.full((size+1, size+1), np.inf)
    tail = np.empty(size+1)
    for s in range(size+1):
        d = np.arange(s+1, size+1)
        edge[s,d] = cumulative[s,d-1] - cumulative[s,s] + costs[d,d-1]
        tail[s] = cumulative[s,size] - cumulative[s,s]
    dp = np.full((size+1,size+1), np.inf)
    dp[0,0] = 0.
    pred = np.zeros(dp.shape, dtype=int)
    loss = []
    choices = []
    for count in range(size+1):
        if count:
            incoming = dp[count-1,:,None] + edge
            pred[count] = np.argmin(incoming, axis=0)
            dp[count] = np.min(incoming, axis=0)
        last = int(np.argmin(dp[count]+tail))
        best = float((dp[count,last]+tail[last])/size)
        path = []
        for used in range(count, 0, -1):
            path.append(last-1)
            last = int(pred[used,last])
        path.reverse()
        if len(set(path)) != count or abs(prefix_path(prefix,set(path))[:,0].mean()-best)>1e-10:
            raise ValueError("prefix witness fails at its exact budget")
        loss.append(best)
        choices.append(path)
    return np.asarray(loss), choices


def check_short_prefix(prefix):
    n = 10
    small = prefix[:n+1,:n]
    loss, _ = prefix_optima(small)
    direct = [min(float(prefix_path(small, c)[:,0].mean()) for c in combinations(range(n), k))
              for k in range(n+1)]
    err = max(abs(loss-direct))
    if err>1e-10:
        raise ValueError("all 1024 schedules on the short prefix disagree")
    return float(err)


def pool_documents(losses):
    # Distinct domains and documents are allowed to use hindsight and any number of writes.
    total = np.zeros(1)
    predecessors = []
    for curve in losses:
        width = len(total)+len(curve)-1
        table = np.full((len(curve), width), np.inf)
        for k, value in enumerate(curve):
            table[k,k:k+len(total)] = total+value
        predecessors.append(np.argmin(table,axis=0))
        total = np.min(table,axis=0)
    allocations = []
    for budget in range(len(total)):
        used = []
        for pred in reversed(predecessors):
            count = int(pred[budget])
            used.append(count)
            budget -= count
        allocations.append(used[::-1])
    return total/len(losses), allocations


def envelope(losses, units_per_action, native, length):
    pooled, allocations = pool_documents(losses)
    increment = 2*(native[1][0]-native[0][0]) * units_per_action / (len(losses)*length)
    # The lower convex hull includes randomization. Pareto-dominated higher-cost points cannot improve the ratio.
    hull = []
    for k,q in enumerate(pooled):
        if hull and q >= pooled[hull[-1]]:
            continue
        while len(hull)>=2:
            a,b = hull[-2:]
            if (q-pooled[b])*(b-a) > (pooled[b]-pooled[a])*(k-b):
                break
            hull.pop()
        hull.append(k)

    def point(x):
        quality = float(np.interp(x,hull,pooled[hull]))
        paid = native[0][0] + increment*x
        ordinary = min_cost(quality,native)
        return dict(total_actions=float(x), mean_matrix_GB=float(paid), kl=quality, ordinary_GB=float(ordinary),
                    matched_kl_ratio=float(ordinary/paid), gap_to_1_15=float(quality-affordable_kl(1.15*paid,native)))

    candidates = list(map(float,hull))
    for a,b in zip(hull,hull[1:]):
        for _,q in native:
            if pooled[b]<q<pooled[a]:
                candidates.append(a+(b-a)*(pooled[a]-q)/(pooled[a]-pooled[b]))
    best = max(map(point,candidates),key=lambda p:p["matched_kl_ratio"])
    grid = max(point(x)["matched_kl_ratio"] for x in np.linspace(0,hull[-1],2049))
    if not -1e-11<=best["matched_kl_ratio"]-grid<.002:
        raise ValueError("dense resource grid and hull disagree")
    return dict(best=best, grid_max=grid, hull_actions=hull, min_kl_exact_counts=pooled.tolist(),
                per_doc_counts=allocations)
