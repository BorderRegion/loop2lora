"""Necessary seven-request work across exclusive prefills, permitting any within-gap ordering."""
import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from elastic_arrival_envelope import digest
from elastic_deadline_graph import graph
from elastic_deadline_programs import evidence, read
from elastic_insertion_order_bounds import prefill_windows
from elastic_seven_windows import LinearProgram
from elastic_source_program import fee


ACCOUNTS = Path("evidence/227/accounts.json")
PRICES = Path("evidence/225/prices.json")
INF = 1 << 55
MS = 1_000_000
ZERO = (0, 0, 0)


@dataclass
class Barrier:
    row: int | None
    release: int
    due: int
    duration: int
    minimum_words: dict


def barriers(panel, order, graphs, end, checkpoints):
    early, late = prefill_windows(order,panel.by,panel.pref)
    result = []
    max_draft=max(fee(panel.profiles,(2048,)*k,"2048_tail") for k in range(1,5))
    max_charge = max(panel.core)+max(panel.head)+max_draft
    sizes = {r:max((a.anchor+a.emitted for a in arcs),default=0) for r,(_,arcs) in graphs.items()}
    for j,r in enumerate(order):
        o=panel.by[r]
        result.append(Barrier(r,o.release,o.first_due,panel.pref[r],{}))
        if not checkpoints:
            continue
        # No ordered prefill can contain any of these deadlines. The instant
        # just before the call straddling t (or t during an idle period) is a
        # valid global cut; requiring an exact device boundary at t is not.
        left=late[r][1]
        right=early[order[j+1]][0] if j+1<len(order) else end
        stamps={panel.by[i].first_due+k*panel.by[i].gap for i,h in sizes.items() for k in range(1,h+1)}
        in_gap=sorted(t for t in stamps if left<t<right)
        if checkpoints=="ends" and in_gap:
            in_gap=sorted({in_gap[0],in_gap[-1]})
        if checkpoints=="first":
            in_gap=in_gap[:1]
        if checkpoints=="first_conflict":
            critical=read(Path("evidence/225/cutoff.json"))["first_impossible_event_ns"]
            in_gap=[t for t in in_gap if t==critical]
        for stamp in in_gap:
            quota={i:min(h,max(0,(stamp-panel.by[i].first_due)//panel.by[i].gap)) for i,h in sizes.items()}
            result.append(Barrier(None,max(early[r][1],stamp-max_charge),stamp,0,quota))
    return result


def streams(panel, offers, guests, mode, guest_upper=None):
    sources = dict(offers)
    for row, g in guests.items():
        r = int(row)
        candidates = g["mask"]
        if candidates is None:
            candidates = [12 if r == 16114 and mode != "copy_only" else 0]*g["horizon"]
        if r == 16114 and guest_upper is not None:
            assert mode=="paid_perfect" and len(guest_upper)==g["horizon"] and all(0<=v<=12 for v in guest_upper)
            candidates = guest_upper
        sources[r] = dict(copy=g["copy"], mask=candidates, horizon=g["horizon"])
    result = {}
    for r, o in sources.items():
        copied = o["copy"]
        if mode == "all_free" or (mode == "unknown_free" and r == 16114):
            copied = list(map(max, zip(copied, o["mask"], strict=True)))
        size, arcs = graph(panel.by[r], dict(copy=copied, mask=o["mask"]),
                           o["horizon"], detached=mode != "all_free")
        if mode == "all_free":
            arcs = [replace(a, kind=(a.kind[0], 0, 0)) for a in arcs]
        result[r] = (size, arcs)
    return result


def times(stops, r, size, arcs, end, single):
    """Exact earliest and latest feasible state times in this request's projection."""
    n = len(stops)
    gate = next(j for j,b in enumerate(stops) if b.row==r)
    position=[None]*size
    for a in arcs:
        for v, p in ((a.source,a.anchor),(a.target,a.anchor+a.emitted)):
            assert position[v] in (None,p)
            position[v]=p
    early = [[INF]*size for _ in range(n+1)]
    early[0][0] = 0
    for j in range(n+1):
        row = early[j]
        if j > gate:
            for a in arcs:
                stop = row[a.source] + single(a.kind)
                if stop <= min(end, a.due) and stop < row[a.target]:
                    row[a.target] = stop
        if j < n:
            b = stops[j]
            for v, t in enumerate(row):
                stop = max(t, b.release) + b.duration
                if position[v]>=b.minimum_words.get(r,0) and stop <= min(b.due, end):
                    early[j+1][v] = stop

    late = [[-INF]*size for _ in range(n+1)]
    late[n][-1] = end
    for j in reversed(range(n+1)):
        row = late[j]
        if j < n:
            b = stops[j]
            for v, t in enumerate(late[j+1]):
                start = min(t, b.due)-b.duration
                if position[v]>=b.minimum_words.get(r,0) and start >= b.release:
                    row[v] = start
        if j > gate:
            for a in reversed(arcs):
                start = min(row[a.target], a.due)-single(a.kind)
                row[a.source] = max(row[a.source], start)
    assert late[0][0] >= 0 and early[n][-1] <= end
    return early, late, position


def assign_request(lp, stops, r, size, arcs, end, starts, work, single):
    early, late, position = times(stops, r, size, arcs, end, single)
    n=len(stops)
    gate=next(j for j,b in enumerate(stops) if b.row==r)
    balance = defaultdict(list)
    for j in range(n+1):
        if j > gate:
            for a in arcs:
                if early[j][a.source] + single(a.kind) > min(late[j][a.target], a.due):
                    continue
                x = lp.var(1)
                balance[j,a.source].append((x,1))
                balance[j,a.target].append((x,-1))
                work[j][r][a.kind].append(x)
        if j == n:
            continue
        b = stops[j]
        not_before, not_after = [], []
        for v in range(size):
            lo = max(early[j][v], b.release)
            hi = min(b.due, late[j+1][v])-b.duration
            if lo > hi or position[v]<b.minimum_words.get(r,0):
                continue
            x = lp.var(1)
            balance[j,v].append((x,1))
            balance[j+1,v].append((x,-1))
            not_before.append((x,lo/MS))
            not_after.append((x,-hi/MS))
        lp.bound(not_before+[(starts[j],-1)], 0)
        lp.bound(not_after+[(starts[j],1)], 0)
    for key, terms in balance.items():
        lp.equal(terms, int(key == (0,0))-int(key == (n,size-1)))


def packing(lp, work, kind_group, tariff, max_calls):
    """Layered flow enumerates the convex hull of joint choices, one action per owner."""
    source = (0, ())
    previous = {source: []}
    for r in sorted(work):
        legal = [kind for kind in sorted(work[r]) if kind_group(kind)]
        if not legal:
            continue
        following = defaultdict(list)
        used = defaultdict(list)
        for state, incoming in previous.items():
            outgoing = []
            for kind in [ZERO, *legal]:
                target, heads, band = kind
                width = state[0]+target+heads
                bands = tuple(sorted((*state[1], band))) if band else state[1]
                if width + 13*len(bands) > 64:
                    continue
                var = lp.var(max_calls)
                outgoing.append((var,1))
                following[width,bands].append((var,-1))
                if kind != ZERO:
                    used[kind].append((var,1))
            # At the zero state additional empty calls can originate. Deleting
            # empty prefixes later yields the same physical configurations.
            if state != source:
                lp.equal(incoming+outgoing, 0)
        for kind in legal:
            lp.equal(used[kind]+[(x,-1) for x in work[r][kind]], 0)
        previous = following
    bill = []
    for (width, bands), entries in previous.items():
        amount = tariff(width, bands)
        if amount:
            bill.extend((j,amount/MS) for j,_ in entries)
    return bill


def build(mode, guest_upper=None, checkpoints=False):
    p, order, _, offers = evidence()
    accounts = read(ACCOUNTS)
    end = accounts["deadline_ns"]
    graphs = streams(p, offers, accounts["guests"], mode, guest_upper)
    stops=barriers(p,order,graphs,end,checkpoints)

    @cache
    def core_bill(width, bands):
        return max(p.core[width], fee(p.profiles, bands, "2048_tail") if bands else 0)

    @cache
    def single(kind):
        w, h, d = kind
        return core_bill(w, (d,) if d else ()) + p.head[h]

    # Tariffs are monotone for deleting work from a physical call. Thus each
    # actual stand-alone edge price is also safe in the one-request projection.
    assert all(a <= b for a,b in zip(p.core,p.core[1:]))
    assert all(a <= b for a,b in zip(p.head,p.head[1:]))
    lp = LinearProgram()
    starts, overtime = [], []
    work = [defaultdict(lambda: defaultdict(list)) for _ in range(len(stops)+1)]
    for b in stops:
        x = lp.var((b.due-b.duration)/MS)
        lp.bound([(x,-1)], -b.release/MS)
        starts.append(x)
    for r,(size,arcs) in graphs.items():
        assign_request(lp, stops, r, size, arcs, end, starts, work, single)
    for j, jobs in enumerate(work):
        budget = end/MS if j == len(stops) else 0
        terms = []
        if j:
            terms.append((starts[j-1],1))
            budget -= stops[j-1].duration/MS
        if j < len(stops):
            terms.append((starts[j],-1))
        lp.bound(terms.copy(),budget)
        body = packing(lp, jobs, lambda k: bool(k[0] or k[2]), core_bill, 1024)
        heads = packing(lp, jobs, lambda k: bool(k[1]), lambda w,_: p.head[w], 1024)
        t = lp.var(end/MS, 1)
        overtime.append(t)
        lp.bound(terms+body+heads+[(t,-1)],budget)
    return lp, stops, starts, overtime, end


def dual_certificate(lp, y, z, q):
    """Finite variable upper bounds give an integer, outward-safe Lagrange certificate."""
    residual = [round(x*MS)*q for x in lp.cost]
    bound = 0
    for rows, rhs, dual in ((lp.eq, lp.rhs, y), (lp.ub, lp.limit, z)):
        for row, b, multiplier in zip(rows,rhs,dual,strict=True):
            if multiplier == 0:
                continue
            bound += round(b*MS)*multiplier*MS
            for j, a in row:
                residual[j] -= round(a*MS)*multiplier
    bound += sum(min(0,v)*round(upper*MS) for v,upper in zip(residual,lp.upper,strict=True))
    return bound//(q*MS)


def solve(mode, output, guest_upper=None, checkpoints=False, method="highs"):
    lp, stops, starts, overtime, end = build(mode, guest_upper, checkpoints)
    eq, ub = lp.matrix(lp.eq), lp.matrix(lp.ub)
    result = linprog(lp.cost, A_eq=eq, b_eq=lp.rhs, A_ub=ub, b_ub=lp.limit,
                     bounds=list(zip([0]*len(lp.upper),lp.upper)), method=method,
                     options={"time_limit":16 if method=="highs-ipm" else 29})
    info = dict(mode=mode, order=[b.row for b in stops if b.row is not None], deadline_ns=end, variables=len(lp.upper),
                equalities=len(lp.eq), inequalities=len(lp.ub), nonzeros=eq.nnz+ub.nnz,
                status=result.status, message=result.message)
    if guest_upper is not None:
        info["guest_upper"] = guest_upper
    if method!="highs":
        info["method"]=method
    if checkpoints:
        info["barriers"]=[vars(b) for b in stops]
        info["checkpoint_selection"]=checkpoints
    if result.success:
        x = result.x
        violation = max(np.max(abs(eq@x-lp.rhs)), np.max(ub@x-lp.limit), np.max(-x), np.max(x-lp.upper))
        assert violation < 1e-5
        info.update(overtime_ms=result.fun, gap_overtime_ms=x[overtime].tolist(), prefill_starts_ms=[
                    x[k] for k,b in zip(starts,stops,strict=True) if b.row is not None],
                    maximum_violation=float(violation), primal=[(j,float(x[j])) for j in np.flatnonzero(x)])
        if result.fun > 1e-5:
            scale=10**9
            y = [round(v*scale) for v in result.eqlin.marginals]
            z = [min(0,round(v*scale)) for v in result.ineqlin.marginals]
            info.update(certified_overtime_ns=dual_certificate(lp,y,z,scale),dual_scale=scale,
                        equality_dual=[(i,int(v)) for i,v in enumerate(y) if v],
                        inequality_dual=[(i,int(v)) for i,v in enumerate(z) if v])
    with output.open("x") as stream:
        json.dump(dict(sources={str(p):digest(p) for p in (ACCOUNTS,PRICES,Path("evidence/226/measure.json"))},
                       result=info),stream,separators=(",",":"),default=int)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all_free","unknown_free","paid_perfect","copy_only"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--guest-upper",nargs=14,type=int)
    parser.add_argument("--checkpoints",choices=("first","ends","all","first_conflict"))
    parser.add_argument("--method",choices=("highs","highs-ipm"),default="highs")
    args = parser.parse_args()
    solve(args.mode,args.output,args.guest_upper,args.checkpoints,args.method)
