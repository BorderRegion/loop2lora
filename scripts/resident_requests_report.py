"""Report actually resident caches and same-backend BF16 worker throughput."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(path):
    rows=read(path)
    setup=rows[0]
    steps=setup["steps"]
    groups={}
    for r in rows:
        if r["kind"]=="batch":
            key=f"{r['layout']}{r['width']}"
            groups.setdefault(key,[]).append(r)
    times={}
    for key,records in groups.items():
        width=records[0]["width"]
        if len(records)!=2 or any(len(r["step_s"])!=steps for r in records):
            raise ValueError("incomplete timed batch")
        total=sum(r["seconds"] for r in records)
        times[key]=dict(seconds=[r["seconds"] for r in records],tokens=width*steps*2,
                        tokens_s=width*steps*2/total,ms_per_step=1000*total/(steps*2))
    residents={p:[{k:r[k] for k in ("count","cache_bytes","allocated","reserved","peak","seconds")}
                  for r in rows if r["kind"]=="resident" and r["layout"]==p] for p in ("dense","compact")}
    quality={setup["books"][str(r["i"])]["name"]:dict(max_kl=max(r["token_kl"]),mean_kl=mean(r["token_kl"]),
                mean_nll_delta=mean(r["nll_excess"]),agreement=sum(r["agreement"]),positions=len(r["agreement"]),
                single_tokens_s=steps/r["seconds"]) for r in rows if r["kind"]=="quality"}
    equal=next((r for r in rows if r["kind"]=="equal_width"),None)
    ratio=times["compact3"]["tokens_s"]/times["dense2"]["tokens_s"] if "compact3" in times else None
    full=not rows[-1]["reason"] and len(quality)==3
    gates=dict(residency=len(residents["compact"])==3 and "compact3" in times,
               equal_width=bool(equal and equal["max_logp"]<=.001 and equal["top_matches"]==2*steps),
               throughput=ratio is not None and ratio>=1.15,
               quality=full and all(v["max_kl"]<=.01 and v["mean_nll_delta"]<=.05 and v["agreement"]/steps>=.95
                                    for v in quality.values()))
    directories=[r for r in rows if r["kind"]=="directory"]
    result=dict(residents=residents,timing=times,quality=quality,equal_width=equal,throughput_ratio=ratio,
                three_dense_bytes=3*setup["raw_dense_cache_each"],device_bytes=setup["total_device_bytes"],
                gates=gates,certified_warm_gain=all(gates.values()),complete=rows[-1])
    if directories:
        result["directories"]=directories
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2,allow_nan=False))
