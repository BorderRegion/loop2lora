"""Check native controls and the fraction of fifth-loop decisions and KL recovered."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path

from candidate_margins_report import arm_summary, read


def summarize(raw,reference):
    rows,old = read(raw),read(reference)
    setup = rows[0]
    if rows[-1]["kind"]!="complete" or setup["reference_sha256"]!=hashlib.sha256(reference.read_bytes()).hexdigest():
        raise ValueError("incompatible reference")
    doc = {(r["corpus"],r["i"]):r for r in old if r["kind"]=="document"}
    seen = {(r["corpus"],r["i"]):r for r in rows if r["kind"]=="document"}
    if set(doc)!=set(seen) or any(doc[k]["token_sha256"]!=seen[k]["token_sha256"] for k in doc):
        raise ValueError("different pairings")
    orig = {(r["corpus"],r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    arms = {(r["corpus"],r["i"],r["arm"]):r for r in rows if r["kind"]=="arm"}
    margin = {(r["corpus"],r["i"]):r["margin"] for r in old if r["kind"]=="geometry" and r["source"]=="q4"}
    names = {"bf8","q4",*[a+"_"+f for a in ("current","replay","oldkv") for f in ("current","replay")]}
    if len(arms)!=len(doc)*len(names):
        raise ValueError("incomplete interventions")
    out = {}
    for corpus in ("wiki_test","pg19"):
        keys = [k for k in doc if k[0]==corpus]
        def choices(arm):
            return [x for k in keys for x in arms[*k,arm]["chosen"]]
        truth,base = choices("bf8"),choices("q4")
        gap = [x for k in keys for x in margin[k]]
        near = [j for j,v in enumerate(gap) if v<=setup["threshold"]]
        scores = {}
        for arm in sorted(names):
            for k in keys:
                r = arms[*k,arm]
                if arm in ("bf8","q4","current_current"):
                    ref = orig[*k,"q5" if arm=="current_current" else arm]
                    if r["chosen"]!=ref["chosen"] or any(abs(r[m]-ref[m])>1e-5 for m in ("nll","kl","top1")):
                        raise ValueError("different native control")
                if "_" in arm:
                    a,f = arm.split("_")
                    calls = dict(attn_replay=4*int(a=="replay"),ffn_replay=4*int(f=="replay"),reads=4*int(a!="replay"))
                    if r["calls"]!=calls:
                        raise ValueError("different physical calls")
            q = choices(arm)
            m = arm_summary([arms[*k,arm] for k in keys],base,truth)
            close = [int(q[j]==truth[j])-int(base[j]==truth[j]) for j in near]
            scores[arm] = dict(**m,near_corrected=close.count(1),near_broken=close.count(-1),near_net=sum(close))
        full,shallow = scores["current_current"],scores["q4"]
        for arm,s in scores.items():
            s["near_fraction"] = s["near_net"]/full["near_net"]
            s["kl_fraction"] = (shallow["kl"]-s["kl"])/(shallow["kl"]-full["kl"])
            s["meets_both"] = s["near_fraction"]>=.8 and s["kl_fraction"]>=.8
        if not isclose(full["kl_fraction"],1.) or not isclose(shallow["near_fraction"],0.):
            raise ValueError("invalid reference statistics")
        out[corpus] = dict(n=len(base),near=len(near),scores=scores)
    eligible = [a for a in names-{"bf8","q4","current_current"} if all(c["scores"][a]["meets_both"] for c in out.values())]
    return dict(setup=setup,corpora=out,qualifying_simplifications=sorted(eligible),complete=rows[-1])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("ref",type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.raw,args.ref),indent=2))
