"""Necessary workload on every customer subset in a time-sliced, divisible seven-request relaxation."""
import argparse
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from elastic_arrival_envelope import digest
from elastic_deadline_programs import evidence, read
from elastic_insertion_order_bounds import prefill_windows


SCALE = 10**6  # One millisecond in nanoseconds, also the scale for an upward-rounded throughput ratio.


class LinearProgram:
    def __init__(self):
        self.upper = []
        self.cost = []
        self.eq = []
        self.rhs = []
        self.ub = []
        self.limit = []

    def var(self, upper, cost=0):
        j = len(self.upper)
        self.upper.append(upper)
        self.cost.append(cost)
        return j

    def equal(self, terms, rhs):
        self.eq.append(terms)
        self.rhs.append(rhs)

    def bound(self, terms, upper):
        self.ub.append(terms)
        self.limit.append(upper)

    def matrix(self, rows):
        x, y, z = [], [], []
        for i, row in enumerate(rows):
            for j, value in row:
                x.append(i)
                y.append(j)
                z.append(value)
        return coo_matrix((z, (x, y)), shape=(len(rows), len(self.upper))).tocsr()


def build(panel, order, offers, guests, end):
    early, late = prefill_windows(order, panel.by, panel.pref)
    all_offers = dict(offers)
    for k, g in guests.items():
        r = int(k)
        n = g["horizon"]
        all_offers[r] = dict(horizon=n, copy=g["copy"], mask=g["mask"] if g["mask"] is not None else [12]*n)
    rows = sorted(r for r, g in all_offers.items() if g["horizon"])
    boundaries = {0, end}
    for r in order:
        boundaries.update((*early[r], *late[r], panel.by[r].release, panel.by[r].first_due))
    for r in rows:
        o = panel.by[r]
        for i in range(1, all_offers[r]["horizon"]+1):
            boundaries.add(o.first_due+i*o.gap)
    boundaries = sorted(t for t in boundaries if 0 <= t <= end)
    bins = list(zip(boundaries[:-1], boundaries[1:], strict=True))
    model = LinearProgram()
    overtime = [model.var(end/SCALE, cost=1) for _ in bins]
    active = [model.var(end/SCALE) for _ in bins]
    prefill = [[] for _ in bins]
    for r in order:
        pieces = []
        for s, (a,b) in enumerate(bins):
            available = min(b, late[r][1]) - max(a, early[r][0])
            if available > 0:
                j = model.var(min(available, panel.pref[r])/SCALE)
                pieces.append((j, 1))
                prefill[s].append((j, 1))
        model.equal(pieces, panel.pref[r]/SCALE)
    for s,(a,b) in enumerate(bins):
        model.bound(prefill[s] + [(active[s],1), (overtime[s],-1)], (b-a)/SCALE)

    occupied = [{r: {} for r in rows} for _ in bins]
    groups = {}
    for r in rows:
        o = panel.by[r]
        source = all_offers[r]
        n = source["horizon"]
        earliest = [early[r][1]] + [end+1]*n
        flow = [[] for _ in range(n+1)]
        sizes = {}
        for i in range(n):
            if earliest[i] > end:
                continue
            up = min(n-i, 1+max(source["copy"][i], source["mask"][i]))
            due = o.first_due+(i+1)*o.gap
            for w in range(1, up+1):
                finish = earliest[i]+o.depth*panel.core[w]
                if finish > due:
                    continue
                earliest[i+w] = min(earliest[i+w], finish)
                j = model.var(1)
                flow[i].append((j,1))
                flow[i+w].append((j,-1))
                parts = []
                for s,(a,b) in enumerate(bins):
                    if a >= due or b <= earliest[i]:
                        continue
                    piece = model.var(o.depth)
                    parts.append((piece,1))
                    occupied[s][r].setdefault(w,[]).append(piece)
                model.equal(parts+[(j,-o.depth)],0)
                sizes[i,w] = j
        for i,terms in enumerate(flow):
            model.equal(terms, int(i==0)-int(i==n))
        groups[r] = sizes

    @lru_cache(maxsize=None)
    def rate(shapes, metric):
        best = np.full(65,-10**15,dtype=np.int64)
        best[0] = 0
        for widths in shapes:
            nxt = best.copy()
            for w in widths:
                standalone = panel.core[w] if metric == 0 else w*panel.core[1]
                np.maximum(nxt[w:],best[:-w]+standalone,out=nxt[w:])
            best = nxt
        return max((int(best[w])*SCALE+panel.core[w]-1)//panel.core[w]
                   for w in range(1,65) if best[w]>0)

    for s, assignments in enumerate(occupied):
        present = [r for r in rows if assignments[r]]
        for size in range(1,len(present)+1):
            for subset in combinations(present,size):
                shapes = tuple(sorted(tuple(sorted(assignments[r])) for r in subset))
                for metric in range(2):
                    if size == 1 and metric == 1:
                        continue
                    terms = []
                    ceiling = rate(shapes, metric)
                    for r in subset:
                        for w, variables in assignments[r].items():
                            value = (panel.core[w] if metric==0 else w*panel.core[1])/SCALE
                            terms.extend((j,value) for j in variables)
                    model.bound(terms+[(active[s],-ceiling/SCALE)],0)
    return model, bins, overtime, groups


def main(accounts, output):
    panel, order, _, offers = evidence()
    data = read(accounts)
    model, bins, overtime, groups = build(panel, order, offers, data["guests"], data["deadline_ns"])
    eq, ub = model.matrix(model.eq), model.matrix(model.ub)
    result = linprog(model.cost, A_ub=ub, b_ub=model.limit, A_eq=eq, b_eq=model.rhs,
                     bounds=list(zip([0]*len(model.upper),model.upper)), method="highs",
                     options={"time_limit":25})
    if not result.success:
        raise RuntimeError(result.message)
    x = result.x
    residual = max(np.max(abs(eq@x-model.rhs)), np.max(ub@x-model.limit),
                   np.max(-x), np.max(x-model.upper))
    assert residual < 1e-5
    detail = dict(objective_overtime_ms=result.fun, maximum_abs_violation=residual,
                  bins=len(bins), equality_rows=eq.shape[0], inequality_rows=ub.shape[0],
                  variables=len(x), nonzeros=eq.nnz+ub.nnz,
                  nonzero_primal=[(j,float(v)) for j,v in enumerate(x) if v!=0],
                  selected_widths={r:[(i,w,round(x[j],8)) for (i,w),j in options.items() if x[j]>1e-8]
                                   for r,options in groups.items()},
                  overtime_by_interval=[(a,b,x[j]) for (a,b),j in zip(bins,overtime,strict=True) if x[j]>1e-8])
    if result.fun>1e-6:
        # Verify a dual lower bound without trusting floating point stationarity.
        eqdual = [round(v*SCALE) for v in result.eqlin.marginals]
        ubdual = [min(0,round(v*SCALE)) for v in result.ineqlin.marginals]
        residuals = [round(c*SCALE**2) for c in model.cost]
        bound = 0
        for terms, rhs, dual in ((model.eq,model.rhs,eqdual),(model.ub,model.limit,ubdual)):
            for row,b,y in zip(terms,rhs,dual,strict=True):
                bound += round(b*SCALE)*y*SCALE
                for j,k in row:
                    residuals[j] -= round(k*SCALE)*y
        bound += sum(min(0,v)*round(h*SCALE) for v,h in zip(residuals,model.upper,strict=True))
        detail["certified_minimum_overtime_ns"] = bound//(SCALE**2)
        detail["dual_scale"] = SCALE
        detail["dual_equalities"] = [(i,v) for i,v in enumerate(eqdual) if v]
        detail["dual_inequalities"] = [(i,v) for i,v in enumerate(ubdual) if v]
    with output.open("x") as stream:
        json.dump(dict(sources={accounts.name:digest(accounts),"source_shapes":digest(Path("evidence/226/measure.json"))},
                       result=detail, scope="Divisible target workloads, all correct prefixes available free, "
                       "zero head and adapter costs. Prefills are divisible inside their ordered windows. "
                       "Fractional blocks may run concurrently; necessary conditions only."),stream,separators=(",",":"))
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("accounts", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    main(args.accounts,args.output)
