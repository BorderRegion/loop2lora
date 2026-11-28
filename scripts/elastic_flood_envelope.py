"""Certify complete-request exclusions with public draft runs and arbitrary mixed block scheduling."""

import argparse
from fractions import Fraction
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from elastic_arrival_envelope import CORE, digest
from elastic_arrival_schedule import costs, load_refs, prefill_prices
from elastic_entry_sources import LOGS
from elastic_flood_service import ROOT, TAPES, isolated, load_tapes, matched
from elastic_mixed_draft_bound import CAP, PACKET, whole_packet_tariff


NS = 10**9


def block_frontier(hits):
    # For a known prefix, b outputs need the first b-1 proposals to match. The last
    # output can always be bought as the ordinary correction / bonus.
    n = len(hits)
    front = [dict() for _ in range(n + 1)]
    front[0][0] = 0
    for i, h in enumerate(hits):
        for drafts, cycles in front[i].items():
            for step in range(1, min(h+1, n-i) + 1):
                count = drafts + (step > 1)
                nxt = front[i+step]
                nxt[count] = min(nxt.get(count, n+1), cycles+1)
    result = []
    for d, c in sorted(front[n].items()):
        if not result or c < result[-1][1]:
            result.append((d, c))
    return result


def epochs(rows):
    cuts = sorted({x for r in rows for x in (r["release"], r["first_due"], r["begin"], r["end"])})
    result = []
    for t, u in zip(cuts, cuts[1:]):
        active = tuple(i for i,r in enumerate(rows) if r["begin"] <= t < u <= r["end"])
        pre = tuple(i for i,r in enumerate(rows) if r["release"] <= t < u <= r["first_due"])
        result.append((u-t, active, tuple(sorted(set(active) | set(pre)))))
    return result


def options(active, work, visit, draft, joint):
    # For fixed participants and total target width, give extra target positions to
    # the eligible lane with the highest marginal credit. All lanes have the same cap.
    for roles in product(range(3), repeat=len(active)):
        d = tuple(i for i,r in zip(active,roles) if r == 2)
        v = tuple(sorted((i for i,r in zip(active,roles) if r == 1), key=lambda i:-work[i]))
        if (not d and not v) or len(d)*PACKET + len(v) > CAP:
            continue
        widths = [1] * len(v)
        reward = sum(draft[i] for i in d) + sum(visit[i] + work[i] for i in v)
        width = len(v)
        yield reward, joint(len(d),width), d, tuple(zip(v,widths))
        for j, i in enumerate(v):
            for _ in range(min(PACKET-1, CAP-len(d)*PACKET-width)):
                widths[j] += 1
                width += 1
                reward += work[i]
                yield reward, joint(len(d),width), d, tuple(zip(v,widths))


def evaluate(rows, windows, weights, joint, head_floor):
    work, visit, draft, scalar = weights
    assert min(x for group in weights for x in group) >= 0
    demand = Fraction(0)
    for i,r in enumerate(rows):
        n, depth = r["successors"], r["depth"]
        demand += work[i]*n*depth + Fraction(scalar[i]*r["prefill"], NS)
        demand += min(visit[i]*depth*c + draft[i]*d + Fraction(scalar[i]*head_floor*(n+PACKET*d), NS)
                      for d,c in r["frontier"])

    @cache
    def core_rate(active):
        best, duration = 0, 1
        for credit,cost,_,_ in options(active, work, visit, draft, joint):
            if credit * duration > best * cost:
                best, duration = credit, cost
        return Fraction(best, duration)
    supply = sum(span * max(core_rate(active), Fraction(max((scalar[i] for i in available), default=0), NS))
                 for span, active, available in windows)
    return demand, supply


def separate(rows, joint, head_floor):
    n = len(rows)
    windows = epochs(rows)
    z = 5*n
    dim = z + len(windows)
    A, b = [], []
    def add(values, limit):
        x = np.zeros(dim)
        for i,v in values:
            x[i] += v
        A.append(x)
        b.append(limit)
    for i,r in enumerate(rows):
        for d,c in r["frontier"]:
            add([(4*n+i,1),(i,-r["successors"]*r["depth"]),(n+i,-c*r["depth"]),(2*n+i,-d),
                 (3*n+i,-(r["successors"]+PACKET*d)*head_floor/NS)],0)
    patterns = set()
    def pattern(e, d, v):
        key = (e, tuple(d), tuple(sorted(v)))
        if key not in patterns:
            patterns.add(key)
            cost = joint(len(d), sum(w for _,w in v))
            add([*((2*n+i,1) for i in d), *((i,w) for i,w in v), *((n+i,1) for i,_ in v),
                 (z+e,-cost/NS)],0)
    for e,(_,active,available) in enumerate(windows):
        for i in available:
            add([(3*n+i,1),(z+e,-1)],0)
        for i in active:
            pattern(e,(i,),())
            pattern(e,(),((i,1),))
            pattern(e,(),((i,PACKET),))
    limit = sum(t for t,_,_ in windows)/NS
    add([(z+e,t/NS) for e,(t,_,_) in enumerate(windows)],limit)
    obj = np.zeros(dim)
    obj[3*n:4*n] = [-r["prefill"]/NS for r in rows]
    obj[4*n:z] = -1
    for _ in range(70):
        opt = linprog(obj, A_ub=np.asarray(A), b_ub=b, bounds=(0,None), method="highs-ds")
        if not opt.success:
            raise ValueError(opt.message)
        if -opt.fun <= limit+1e-8:
            return None
        x = opt.x
        bests = {}
        before = len(patterns)
        for e,(_,active,_) in enumerate(windows):
            if not active:
                continue
            if active not in bests:
                bests[active] = max(options(active, x[:n], x[n:2*n], x[2*n:3*n], joint), key=lambda v:v[0]/v[1])
            value,cost,d,v = bests[active]
            if value*NS > (x[z+e]+1e-9)*cost:
                pattern(e,d,v)
        if len(patterns) == before:
            weights = [[max(0,round(v*10**9)) for v in x[i*n:(i+1)*n]] for i in range(4)]
            demand, supply = evaluate(rows, windows, weights, joint, head_floor)
            if demand > supply:
                return dict(weights=weights, demand=str(demand), supply=str(supply))
            return None
    return None


def count_panel(offers, end, refs, tapes, core, tested_head, joint, pref, head_floor, free_heads):
    rows, excluded = [], []
    for o in offers:
        words = refs[o.row]["words"]
        source = "actual" if o.row in tapes else "perfect"
        tape = tapes.get(o.row, [])
        solo = isolated(o, end, pref[o.row], words, tape, core, tested_head, joint(1,0), source,
                        check_each_block=not free_heads)
        if solo["finish_ns"] is None:
            excluded.append(dict(row=o.row, source=source, observed_words=len(words), complete=refs[o.row]["complete"],
                                 reachable_words=solo["reachable_words"]))
            continue
        n = len(words)-1
        hits = [matched(t[0],words[i+1:]) for i,t in enumerate(tape)] if tape else [PACKET-1]*n
        rows.append(dict(row=o.row, depth=o.depth, successors=n, frontier=block_frontier(hits),
                         prefill=pref[o.row], release=o.release, first_due=o.first_due, begin=o.release+pref[o.row],
                         end=min(end, o.first_due+n*o.gap)))
    assert rows[0]["row"] == offers[0].row
    excluded_sets = []
    possible = [[rows[0]["row"]]]
    for size in range(2,len(rows)+1):
        survive = []
        for rest in combinations(rows[1:],size-1):
            group = [rows[0], *rest]
            ids = [r["row"] for r in group]
            if any(set(c["rows"]) <= set(ids) for c in excluded_sets):
                continue
            proof = separate(group, joint, head_floor)
            if proof:
                excluded_sets.append(dict(rows=ids, proof=proof))
            else:
                survive.append(ids)
        if not survive:
            break
        possible = survive
    return dict(rows=rows, single_lane_excluded=excluded, exclusions=excluded_sets, head_floor_ns=head_floor,
                upper=len(possible[0]), largest_unexcluded=possible)


def main(path):
    offers, end, est, core, head = costs()
    refs = load_refs(LOGS)
    tapes = load_tapes(refs)
    joint = whole_packet_tariff(json.loads(CORE.read_bytes())["price_menus_ns"]["bare_core"])
    usual_head_floor = min(t//w for w,t in enumerate(head) if w)
    panels = {}
    for label, free_heads in product(("paid_guest", "dev"), (False, True)):
        head_floor = 0 if free_heads else usual_head_floor
        tested_head = [0] * len(head) if free_heads else head
        pref = prefill_prices(label, est)
        key = label + ("_free_heads_terminal_only" if free_heads else "")
        panels[key] = count_panel(offers, end, refs, tapes, core, tested_head, joint, pref, head_floor, free_heads)
    with path.open("x") as stream:
        json.dump(dict(sources={str(p):digest(p) for p in [CORE,*TAPES,*LOGS]}, panels=panels,
                       scope="Whole verified blocks with a native single-token alternative and actual draft hits. "
                             "Censored native streams receive a perfect draft through their shortest observed length. "
                             "All cross-request mixtures allowed. An unexcluded set has no feasibility guarantee."),
                  stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
