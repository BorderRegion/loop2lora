"""Price the frozen physical residual path, its two sources and the live-attention control."""

import argparse
import json
from pathlib import Path

from anchor_jacobian_report import price, reference_frontier
from logit_direction import read
from stable_depth_decisions import DOMAINS


def inputs(root):
    ids = (183,185,186,188,189,190,191,192,193,195,196,198,200,201,202)
    return {i:json.loads((root/str(i)/"summary.json").read_text()) for i in ids}


def frontier(prior,d,n):
    j = prior[201]["domains"][d]
    ctrl,hits = reference_frontier(prior,d,j["matched"],j["ledger"],n)
    r = prior[202]
    for a,c in r["costs"].items():
        v = r["domains"][d]["matched"][a]
        ctrl["202_"+a] = (c,v["kl"],v["nll"],v["matches"])
    return ctrl,hits


def ledger(root,prior):
    layers = read(root/"183"/"capture.jsonl")[0]["layers"]
    attention = sum(x["shape"][0]*x["shape"][1]//2+2*x["groups"] for i,x in enumerate(layers) if i%4<2)
    w = 5280
    matrix = 2*w*w
    # Per-token allowance for capturing and transporting both physical sources at two anchors.
    vectors = 512*w*4
    cost = prior[183]["prices"]
    return dict(matrix=matrix,anchor_vectors=vectors,attention_per_loop=attention,
                two_matrix_bank_bytes=8*matrix,one_matrix_cost=cost["q4_5"]+matrix+32*w*4,
                two_matrix_cost=cost["q4_5"]+2*matrix+vectors,source_only_cost=cost["q4_5"]+vectors,
                live_cost=cost["q4_5"]+3*(attention+2*matrix)+16*w*2,
                five=cost["q4_5"],six=cost["q4_6"],eight=cost["q4_8"])


def preflight(root):
    prior = inputs(root)
    book = ledger(root,prior)
    domains = {}
    for d,n in zip(DOMAINS,(384,512),strict=True):
        ctrl,hits = frontier(prior,d,n)
        v = prior[202]["domains"][d]["matched"]
        domains[d] = {key:price(v["native8"],book[key],ctrl,hits,n) for key in
                      ("five","one_matrix_cost","two_matrix_cost","source_only_cost","live_cost")}
        domains[d]["perfect_six_at_two_matrix_cost"] = price(v["native6"],book["two_matrix_cost"],ctrl,hits,n)
    return dict(ledger=book,domains=domains)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(preflight(p.parse_args().root),indent=2,allow_nan=False))
