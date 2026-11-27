"""Price two real recurrent observations and their vocabulary-tree readout."""

import argparse
import json
from pathlib import Path

import numpy as np

from anchor_jacobian_report import price
from sampled_core_price import controls
from stable_depth_decisions import DOMAINS


SOURCES = ("anchor_6","q4_6")


def competitors(root):
    prior,frontier = controls(root)
    last = json.loads((root/"204"/"summary.json").read_text())
    for d,(points,_) in frontier.items():
        for arm,paid in last["domains"][d]["prices"].items():
            m = last["domains"][d]["matched"][arm]
            points["204_"+arm] = (paid["bytes"],m["kl"],m["nll"],m["matches"])
    return prior,frontier


def preflight(root):
    prior,frontier = competitors(root)
    fee = prior[183]
    panel = dict(np.load(root/"192"/"positions.npz",allow_pickle=False))
    out = {}
    for d in DOMAINS:
        length = panel["position"][panel["domain"]==d].astype(float)+1
        c,x = frontier[d]
        target = prior[202]["domains"][d]["matched"]["native8"]
        extra_kv = (2*fee["layout"]["kv_bytes_per_history_token_per_extra_loop"]
                    +fee["layout"]["kv_bytes_per_history_token_for_second_coda"])*float(length.mean())
        tree = 48*65536*4
        out[d] = {}
        for s in SOURCES:
            floor = fee["prices"][s]
            paid = floor+tree+extra_kv
            out[d][s] = dict(source=floor,extra_history=extra_kv,tree_allowance=tree,paid=paid,
                             separate_read=paid+fee["coda_bytes"],perfect=price(target,paid,c,x,len(length)),
                             free_postprocessing=price(target,floor,c,x,len(length)))
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    print(json.dumps(preflight(cli.parse_args().root),indent=2,allow_nan=False))
