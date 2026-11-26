"""Compare full and compact allocations for the same frozen partial-third-loop policy."""

import argparse
import json
from pathlib import Path
from statistics import median

from core_depth_report import read


def report(path, old_path):
    raw, prior=read(path),read(old_path)
    if raw[0]["revision"]!=prior[0]["revision"] or raw[0]["prefix"]!=prior[0]["prefix"]:
        raise ValueError("different original benchmark")
    prior_rows={r["i"]:r for r in prior if r["kind"]=="arm" and r["arm"]=="fixed"}
    names={r["i"]:r["name"] for r in raw if r["kind"]=="document"}
    books={}
    for c in (r for r in raw if r["kind"]=="compare"):
        i=c["i"]
        arms={r["arm"]:r for r in raw if r["kind"]=="arm" and r["i"]==i}
        dense,comp=arms["dense"],arms["compact"]
        if (dense["block_ids"]!=comp["block_ids"] or dense["block_ids"]!=prior_rows[i]["refresh"]["block_ids"]
                or len(c["max_logp"])!=64 or c["top_matches"]!=sum(x==y for x,y in zip(dense["top"],comp["top"],strict=True))):
            raise ValueError("the two paths did not use the same observations")
        summary={}
        for a,r in arms.items():
            summary[a]={k:r[k] for k in ("cache_bytes","peak_bytes","build_s","directory_s","first_s","decode_s","total_s")}
            summary[a]["median_decode_ms"]=median(r["ms"])
        saved=1-comp["cache_bytes"]/dense["cache_bytes"]
        overhead=comp["total_s"]/dense["total_s"]-1
        books[names[i]]=dict(arms=summary,cache_reduction=saved,
             peak_reduction=1-comp["peak_bytes"]/dense["peak_bytes"],request_overhead=overhead,
             comparison_max_logp=max(c["max_logp"]),comparison_max_kl=max(c["kl"]),
             identical_top=c["top_matches"],prior_full_mean_kl=prior_rows[i]["kl"],
             prior_full_nll_excess=prior_rows[i]["nll_excess"],gate=saved>=.20 and overhead<=.05
             and c["top_matches"]==64 and max(c["max_logp"])<=.001)
    return dict(books=books,advance=len(books)==3 and not raw[-1]["reason"] and all(v["gate"] for v in books.values()),
                complete=raw[-1])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("old",type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.raw,args.old),indent=2,allow_nan=False))
