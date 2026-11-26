"""Audit single-request equality and the headroom of a fused four-bit reader."""

import argparse
import json
from pathlib import Path
from statistics import median

from core_depth_report import read


def report(raw, previous):
    data,old=read(raw),read(previous)
    p=next(r for r in data if r["kind"]=="micro")
    times={k:median(v) for k,v in p["device_ms"].items()}
    if times!=p["median_ms"] or data[0]["revision"]!=old[0]["revision"]:
        raise ValueError("inconsistent probe or model")
    result=dict(revision=data[0]["revision"],micro=dict(exact=p["exact"],ms=times,
                speed=times["eager"]/times["fused"],extra_ms_vs_bf16=times["fused"]-times["bf16"]),complete=data[-1])
    if not p["gate"]:
        return result
    arms={r["arm"]:r for r in data if r["kind"]=="arm"}
    c=next(r for r in data if r["kind"]=="compare")
    a,b=arms["eager"],arms["fused"]
    old_ref=next(r for r in old if r["kind"]=="arm" and r["arm"]=="packed")
    if a["cache_bytes"]!=b["cache_bytes"] or a["top"]!=old_ref["top"] or len(c["max_logp"])!=64:
        raise ValueError("incorrect compact comparison")
    by_arm={}
    for arm,r in arms.items():
        by_arm[arm]={k:r[k] for k in ("build_s","first_s","directory_s","decode_s","total_s","cache_bytes","peak_bytes")}
        by_arm[arm]["median_last_56_ms"]=median(r["ms"][-56:])
    speed=a["total_s"]/b["total_s"]
    result.update(arms=by_arm,whole_request_speed=speed,max_logp=max(c["max_logp"]),max_kl=max(c["kl"]),
                  top_matches=c["top_matches"],gate=not data[-1]["reason"] and c["top_matches"]==64
                  and max(c["max_logp"])<=.001 and speed>=1.5 and by_arm["fused"]["median_last_56_ms"]<=155)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("previous",type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.raw,args.previous),indent=2,allow_nan=False))
