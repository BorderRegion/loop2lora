"""Price the single unrestricted-output control conditional on the completed compact experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from anchor_jacobian_report import price, stats
from logit_direction import digest
from sampled_core_price import controls
from stable_depth_decisions import DOMAINS, align, keys


def selected_layout(weights):
    import torch

    groups = []
    for site,bank in enumerate(torch.load(weights,map_location="cpu",weights_only=True)):
        ids = bank["index"]
        idx = ids if site%2 else (96*ids[:,None]+torch.arange(96)).flatten()
        original_groups = sorted(set((idx//128).tolist()))
        groups.append(dict(site=site,columns=len(idx),scale_groups=original_groups))
    return dict(weights_sha=digest(weights),sites=groups)


def completion_cost(root):
    prior,historical = controls(root)
    pre = json.loads((root/"204"/"preflight.json").read_text())
    layout = json.loads((root/"204"/"selected-layout.json").read_text())
    if layout["weights_sha"]!=digest(root/"204"/"weights.pt"):
        raise ValueError("Layout does not match the frozen sampled channels")
    panel,rows = [dict(np.load(root/k/"positions.npz",allow_pickle=False)) for k in ("192","204")]
    order = align(rows,keys(panel))
    output = {}
    for d in DOMAINS:
        selected = order[panel["domain"]==d]
        c,extra = historical[d]
        book = pre[d]["ledger"]
        for a,cost in book["costs"].items():
            v = stats(rows,selected,a)
            c["204_"+a] = (cost,v["kl"],v["nll"],v["matches"])
        reduced = 4*2*660*(8*96+1536)+8*book["per_site_basis"]
        full = 4*2*5280*(8*96+1536)
        fees = dict(wide8=book["costs"]["joint8"]+3*(full-reduced),wide_rows8=book["costs"]["rows8"]+3*(full-reduced))
        # Preserve every distinct original per-output-row scale, including scattered FFN indices.
        cols_q4 = sum(5280*(a["columns"]//2+2*len(a["scale_groups"])) for a in layout["sites"])
        fees["wide_columns8"] = book["costs"]["joint8"]+3*(cols_q4-reduced)
        output[d] = dict(old_output_per_loop=reduced,new_output_per_loop=full,columns_q4_per_loop=cols_q4,costs=fees,
                         at_exact_target={a:price(prior[202]["domains"][d]["matched"]["native8"],f,c,extra,len(selected))
                                          for a,f in fees.items()})
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--layout-from",type=Path)
    args = parser.parse_args()
    print(json.dumps(selected_layout(args.layout_from) if args.layout_from else completion_cost(args.root),
                     indent=2,allow_nan=False))
