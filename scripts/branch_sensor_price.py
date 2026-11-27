"""Price the side-by-side anchored and absolute sign trajectories at a shared weight scan."""

import argparse
import json
from pathlib import Path

import numpy as np

from anchor_jacobian_report import price
from branch_odds_price import competitors
from stable_depth_decisions import DOMAINS


def frontier(root):
    prior,seen = competitors(root)
    report = json.loads((root/"205"/"summary.json").read_text())
    for d,(points,_) in seen.items():
        for a,v in report["domains"][d]["prices"].items():
            m = report["domains"][d]["metrics"][a]
            points["205_"+a] = v["bytes"],m["kl"],m["nll"],m["matches"]
    return prior,seen,report


def preflight(root):
    prev = json.loads((root/"205"/"preflight.json").read_text())
    prior,seen,report = frontier(root)
    panel = dict(np.load(root/"192"/"positions.npz",allow_pickle=False))
    layout = prior[183]["layout"]
    # Compiled cell tables contain two child rate ratios and the payoff of a new true reading.
    coarse = 5*5*6*6*5
    extra = coarse*15
    tree_reads = 96*65536*4
    book = {}
    for d in DOMAINS:
        rows = panel["position"][panel["domain"]==d].astype(float)+1
        old = prev[d]["anchor_6"]
        history = float(rows.mean()*(2*layout["kv_bytes_per_history_token_per_extra_loop"]+
                                     layout["kv_bytes_per_history_token_for_second_coda"]))
        single = old["source"]+history+tree_reads+12*coarse
        dual = old["source"]+2*history+tree_reads+12*extra
        c,h = seen[d]
        m = report["domains"][d]["metrics"]["anchor_6_best_free"]
        target = prior[202]["domains"][d]["matched"]["native8"]
        book[d] = dict(scan_floor=old["source"],history_per_extra_lane=history,vector_allowance=tree_reads,
                       single_table=12*coarse,dual_table=12*extra,single=single,dual=dual,
                       duplicated_core_and_head=dual+2*layout["scans"]["1"]+prior[183]["coda_bytes"],
                       ideal_thirty_two={a:price(m,fee,c,h,len(rows)) for a,fee in (("single",single),("dual",dual))},
                       perfect_native={a:price(target,fee,c,h,len(rows)) for a,fee in (("single",single),("dual",dual))})
    return book


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    print(json.dumps(preflight(cli.parse_args().root),indent=2,allow_nan=False))
