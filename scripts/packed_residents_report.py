"""Compare packed and dense resident service with matched three-pass prefill quality."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(path,sparse_path):
    rows=read(path)
    reference=json.loads(sparse_path.read_text())
    s=rows[0]
    groups={}
    for r in rows:
        if r["kind"]=="batch":
            groups.setdefault((r["layout"],r["width"]),[]).append(r)
    timing={}
    for (layout,w),runs in groups.items():
        if len(runs)!=2 or any(len(r["step_s"])!=s["steps"] for r in runs) or runs[0]["top"]!=runs[1]["top"]:
            raise ValueError("incomplete or inconsistent batch timing")
        wall=sum(r["seconds"] for r in runs)
        tokens=2*s["steps"]*w
        timing[layout+str(w)]={"tokens":tokens,"tokens_s":tokens/wall,"ms_per_step":1000*wall/(2*s["steps"]),
                               "seconds":[r["seconds"] for r in runs]}
    quality={}
    for r in rows:
        if r["kind"]=="quality":
            name=s["books"][str(r["i"])]["name"]
            if not all(len(r[k])==s["steps"] for k in ("token_kl","equal_top","nll_excess")):
                raise ValueError("incomplete paired history")
            quality.setdefault(r["layout"],{})[name]=dict(matches=sum(r["equal_top"]),max_kl=max(r["token_kl"]),
                mean_kl=mean(r["token_kl"]),mean_nll_excess=mean(r["nll_excess"]))
    residents={layout:[r for r in rows if r["kind"]=="resident" and r["layout"]==layout] for layout in ("packed","dense")}
    directory={layout:[r for r in rows if r["kind"]=="directory" and r["layout"]==layout] for layout in residents}
    ratio=timing["packed3"]["tokens_s"]/timing["dense2"]["tokens_s"] if "packed3" in timing and "dense2" in timing else None
    paired=len(quality.get("packed",{}))==3 and all(z["matches"]>=23 and z["max_kl"]<=.01 and z["mean_nll_excess"]<=.05
                for z in quality["packed"].values())
    sparse=reference["timing"]["compact3"]["tokens_s"]
    return dict(revision=s["revision"],timing=timing,quality=quality,residents=residents,directories=directory,
                allocation_failures=[r for r in rows if r["kind"]=="allocation_failure"],
                packed3_over_dense2=ratio,packed3_over_prior_sparse3=timing["packed3"]["tokens_s"]/sparse if "packed3" in timing else None,
                gain_at_quality=ratio is not None and ratio>=1.15 and paired and len(quality.get("dense",{}))==2 and not rows[-1]["reason"],
                prior_sparse3_tokens_s=sparse,device_bytes=s["device_bytes"],complete=rows[-1])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("sparse",type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.raw,a.sparse),indent=2,allow_nan=False))
