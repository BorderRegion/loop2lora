"""Split prefill across actual loop boundaries and measure how much prior work must move."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_insertion_clock import Beat, PANELS, Panel, clock_graph, cut_limits, inputs, opportunity


def one_loop(panel):
    split = copy(panel)
    split.beats, split.words = [], {r: [] for r in panel.admitted}
    for op in panel.beats:
        if op.kind == "prefill":
            group = [op]
        else:
            ns = panel.core[len(op.rows)]
            group = [Beat("core", op.rows, op.emitted if t==3 else (), 0, op.begin+t*ns,
                          op.end if t==3 else op.begin+(t+1)*ns) for t in range(4)]
        for v in group:
            for r in v.emitted:
                split.words[r].append(len(split.beats))
            split.beats.append(v)
    return split


def fluid(panel, fair):
    graph, before, after = clock_graph(panel, fair)
    limits = cut_limits(panel, fair)
    # Some vertices following the final work have unbounded latest time.
    # All useful differences are bounded by the largest actual request deadline.
    infinity = 2**59
    candidates = [o for o in panel.offers if o.row not in panel.admitted]
    end = max(o.first_due for o in candidates)
    cuts = sum(e <= end for _, e, _ in limits)
    assert all(e > end for _, e, _ in limits[cuts:])
    A = np.array([[min(x,infinity) for x in g] for g in limits[:cuts]], dtype=np.int64)
    D = np.empty((cuts,cuts), dtype=np.int64)
    for i in range(cuts):
        distances = graph.distances(before[i], after[:cuts])
        D[i] = [min(infinity, distances[v]) for v in after[:cuts]]
    cumulative = np.cumsum([0]+[b.end-b.begin for b in panel.beats[:cuts-1]], dtype=np.int64)
    mandatory = cumulative[None,:] - cumulative[:,None]
    result = {}
    for o in candidates:
        # Require S_i >= release and F_(j-1) <= due simultaneously. For i<j
        # both bounds can hold precisely when the reverse path also permits their separation.
        compatible = (mandatory >= 0) & (A[:,2,None] >= o.release) & (A[None,:,1] <= o.first_due)
        compatible &= D.T >= o.release-o.first_due
        span = np.minimum(D, o.first_due-A[:,1,None])
        span = np.minimum(span, A[None,:,2]-o.release)
        span = np.minimum(span, o.first_due-o.release)
        free = np.where(compatible, span-mandatory, -infinity)
        i,j = map(int,np.unravel_index(free.argmax(), free.shape))
        best = int(free[i,j])
        mono = opportunity(o,limits,panel.pref[o.row])
        # An entry that cannot even place its first and last boundary may have no legal cut.
        if mono["max_prefill_ns"] >= 0:
            assert best >= mono["max_prefill_ns"]
        result[o.row] = dict(max_fluid_ns=None if best == -infinity else best, first_cut=i, last_cut=j,
                             required_incumbent_ns=int(mandatory[i,j]), max_contiguous_ns=mono["max_prefill_ns"],
                             contiguous_cuts=mono["feasible_cuts"], price_ns=panel.pref[o.row])
    return result


def first_open(panel, fair, kind):
    choices = [o for o in panel.offers if o.row not in panel.admitted]
    def trial(k):
        kw = {"core_discount_ppm":k} if kind=="fraction" else {"per_beat_saving":k}
        bounds = cut_limits(panel, fair, **kw)
        return {o.row: q for o in choices if (q:=opportunity(o,bounds,panel.pref[o.row]))["feasible_cuts"]}
    lo = -1
    hi = 10**6 if kind=="fraction" else max(b.end-b.begin for b in panel.beats if b.kind=="core")
    maximum = trial(hi)
    if not maximum:
        return dict(minimum=None, even_free_core=True)
    while hi-lo>1:
        mid=(hi+lo)//2
        if trial(mid):
            hi=mid
        else:
            lo=mid
    assert lo<0 or not trial(lo)
    return dict(minimum=hi, accepted=trial(hi), unit="parts per million" if kind=="fraction" else "ns per original decode beat")


def main(clock,output):
    shared = inputs()
    panels = {}
    for name in PANELS:
        panel = Panel(name, shared)
        variants = {}
        for fair in (False, True):
            four = fluid(panel, fair)
            single = fluid(one_loop(panel), fair)
            assert all(r["max_fluid_ns"] is None or single[k]["max_fluid_ns"] >= r["max_fluid_ns"]
                       for k,r in four.items())
            variants["protect_prior_late" if fair else "contract"] = dict(
                four=four, loop=single,
                earlier_core_fraction=first_open(panel, fair, "fraction"),
                earlier_core_ns=first_open(panel, fair, "constant"))
        panels[name] = variants
    with output.open("x") as f:
        json.dump(dict(source=digest(clock), panels=panels, scope="Same priced incumbent work in the same order. "
                       "Fluid prefill is allowed arbitrarily many zero-cost splits between paid beats. "
                       "The threshold erases only incumbent Core body cost and grants all new decode for free."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clock",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.clock,args.output)
