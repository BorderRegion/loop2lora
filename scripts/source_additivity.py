"""Exact KL/cost frontier conditional on adding the measured isolated source effects."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest, read


def min_cost(quality, native):
    feasible=[c for c,y in native if y<=quality+1e-12]
    for i,(ca,ya) in enumerate(native):
        for cb,yb in native[i+1:]:
            if yb<=quality<=ya and ya>yb:
                w=(ya-quality)/(ya-yb)
                feasible.append(ca+(cb-ca)*w)
    return min(feasible)


def affordable_kl(cost, native):
    values=[y for c,y in native if c<=cost+1e-12]
    for i,(ca,ya) in enumerate(native):
        for cb,yb in native[i+1:]:
            if ca<=cost<=cb:
                w=(cost-ca)/(cb-ca)
                values.append(ya+(yb-ya)*w)
    return min(values)


def frontier(gain, native):
    # Fractional source selection permits an oracle to move work between documents as well as blocks.
    n=len(gain)
    g=np.sort(gain)[::-1]
    kl=native[0][1]-np.r_[0.,np.cumsum(g)]/n
    increments=native[1][0]-native[0][0]
    def point(x):
        q=max(0., float(np.interp(x,np.arange(n+1),kl)))
        paid=native[0][0]+2*increments*x/n
        ordinary=min_cost(q,native)
        needed=affordable_kl(1.15*paid,native)
        return dict(equivalent_sources=x,fraction=x/n,kl=q,cost_GB=paid,
                    feasible_native_GB=ordinary,kl_only_matrix_ratio=ordinary/paid,
                    native_kl_at_1_15_cost=needed,additional_kl_gain_to_that_quality=q-needed)
    knots=list(map(float,range(n+1)))
    for left in range(n):
        a,b=kl[left:left+2]
        if a!=b:
            for _,y in native:
                if min(a,b)<y<max(a,b):
                    knots.append(left+(y-a)/(b-a))
    best=max((point(x) for x in knots),key=lambda x:x["kl_only_matrix_ratio"])
    grid=max(point(x)["kl_only_matrix_ratio"] for x in np.linspace(0,n,2049))
    if not -1e-10<=best["kl_only_matrix_ratio"]-grid<.0005:
        raise ValueError("independent grid and analytic frontier disagree")
    return dict(best=best,quarter=point(n/4),full=point(n),number_of_knots=len(knots),grid_max=grid)


def run(raw,summary):
    rows=read(raw)
    s=json.loads(summary.read_text())
    if s["sources_sha256"]!=digest(raw):
        raise ValueError("wrong source matrix")
    prices=s["native_matrix_bytes"]
    if 2*s["paid_matrix_bytes"]!=prices["native5"]+prices["native6"]:
        raise ValueError("mismatched one-quarter cost")
    results={}
    for corpus,d in s["corpora"].items():
        docs=[r for r in rows if r["kind"]=="document" and r["corpus"]==corpus]
        g=np.concatenate([np.asarray(r["single_gain"]).sum(1) for r in docs])
        native=[(prices[name]/1e9,d["scores"][name]["kl"]) for name in ("native5","native6","native7","native8")]
        if any(b[1]>=a[1] for a,b in zip(native,native[1:])):
            raise ValueError("native qualities are not in depth order on this panel")
        info=frontier(g,native)
        nonadd={name:route["actual_joint_gain"]-route["single_sum_gain"] for name,route in d["routes"].items()}
        info.update(quarter_observed_nonlinear_gains=nonadd,
            full_observed_gain_over_sum=info["full"]["kl"]-d["scores"]["native7"]["kl"])
        results[corpus]=info
    return dict(raw_sha256=digest(raw),summary_sha256=digest(summary),corpora=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("summary",type=Path)
    print(json.dumps(run(**vars(parser.parse_args())),indent=2,allow_nan=False))
