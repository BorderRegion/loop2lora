"""Price simultaneous sampled attention and gated MLP changes on the same live trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from anchor_jacobian_report import price
from residual_transport_price import frontier, inputs
from stable_depth_decisions import DOMAINS


def controls(root):
    prior = inputs(root)
    latest = json.loads((root/"203"/"summary.json").read_text())
    out = {}
    for d,n in zip(DOMAINS,(384,512),strict=True):
        c,h = frontier(prior,d,n)
        for a,v in latest["domains"][d]["prices"].items():
            m = latest["domains"][d]["matched"][a]
            c["203_"+a] = (v["bytes"],m["kl"],m["nll"],m["matches"])
        out[d] = c,h
    return prior,out


def charges(base,positions):
    d,r,b,m,f = 5280,660,12,8*96,1536
    site_basis = 2*d*b
    norm_and_work = 128*d*2 # allowance for anchor reads, normalization, slices and intermediate state per late loop
    fixed = 2*d*(2*d)+norm_and_work
    att_in,ff_in = 4*3*m,4*2*f
    small_a = 2*r*(att_in+4*m)+8*site_basis
    small_f = 2*r*(ff_in+4*f)+8*site_basis
    row_bytes = d//2+2*((d+127)//128)
    raw_rows = (att_in+ff_in)*row_bytes
    captured = 128*d*2
    kv = 3*4*2*m*2
    history = float(kv*np.mean(positions.astype(float)+1))
    candidate = base+captured+3*(fixed+small_a+small_f)
    rows = candidate+3*(raw_rows-2*r*(att_in+ff_in)-8*site_basis)
    costs = dict(joint8=candidate+history,columns8=candidate+history,rows8=rows+history,
                 attention8=base+captured+3*(fixed+small_a)+history,ffn8=base+captured+3*(fixed+small_f))
    return dict(base=base,adapter=2*d*(2*d),per_site_basis=site_basis,small_attention_per_loop=small_a,
                small_ffn_per_loop=small_f,raw_rows_per_loop=raw_rows,temporary_per_loop=norm_and_work,
                anchor_traffic=captured,late_kv_per_history_word=kv,mean_late_history=history,
                joint_before_history=candidate,costs=costs)


def preflight(root):
    prior,thresholds = controls(root)
    panel = dict(np.load(root/"192"/"positions.npz",allow_pickle=False))
    out = {}
    for d in DOMAINS:
        at = panel["position"][panel["domain"]==d]
        book = charges(prior[183]["prices"]["q4_5"],at)
        target = prior[202]["domains"][d]["matched"]["native8"]
        c,h = thresholds[d]
        out[d] = dict(ledger=book,at_exact_target={a:price(target,cost,c,h,len(at)) for a,cost in book["costs"].items()})
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(preflight(p.parse_args().root),indent=2,allow_nan=False))
