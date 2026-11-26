"""Recompute attention kernel eligibility from fixed-input errors and full-model predictions."""

import argparse
import json
from pathlib import Path
from statistics import median

from core_depth_report import read


def report(raw):
    rows=read(raw)
    samples=next(v["observations"] for v in rows if v["kind"]=="fixed_inputs")
    if (rows[0]["fp64_error"]>1e-10 or rows[-1]["seconds"]>85 or
            {(r["depth"],r["layer"]) for r in samples}!={(d,l) for d in range(4) for l in (3,7,15,23)}):
        raise ValueError("different geometry or incomplete fixed-input audit")
    queries=[v for v in rows if v["kind"]=="query"]
    if [v["query"] for v in queries]!=rows[0]["queries"][:len(queries)] or len(queries)<3 and not rows[-1]["reason"]:
        raise ValueError("missing query or resource decision")
    arms={}
    for a in queries[0]["arms"]:
        results=[v["arms"][a] for v in queries]
        errors=[v["checks"][a]["total"]["relative"] for v in samples if "total" in v["checks"].get(a,{})]
        maximum=max(v["kl_to_fp32"] for v in results)
        matches=sum(v["top"]==q["arms"]["fp32"]["top"] for v,q in zip(results,queries,strict=True))
        times=[t*1000 for v in results for t in v["seconds"]]
        eligible=len(queries)==3 and len(errors)==16 and max(errors)<=.012 and maximum<=.01 and matches>=2
        arms[a]=dict(max_fixed_relative=max(errors,default=None),max_model_kl_to_fp32=maximum,top_matches=matches,
                     median_ms=median(times),eligible=eligible)
    good=[k for k,v in arms.items() if v["eligible"]]
    return dict(revision=rows[0]["revision"],seconds=rows[-1]["seconds"],arms=arms,
                fastest_qualified=min(good,key=lambda k:arms[k]["median_ms"]) if good else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2))
