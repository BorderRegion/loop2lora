"""Check paired decode paths and summarize each real book as its own unit."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def main(path, reference):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    ref = [json.loads(s) for s in reference.read_text().splitlines()]
    if (rows[0]["revision"] != ref[0]["revision"] or rows[-1]["kind"] != "complete"
            or ref[-1]["kind"] != "complete"):
        raise ValueError("incomplete or changed model")
    hashes = {r["name"]:r["token_sha256"] for r in ref if r["kind"]=="document"}
    setup = rows[0]
    checks, = [r for r in rows if r["kind"]=="checks"]
    if max(checks["native_max_kl"], checks["masked_max_kl"]) >= .005 or checks["steps"] != 2:
        raise ValueError("short controls failed")
    complete = {r["i"]:r["seconds"] for r in rows if r["kind"]=="document_complete"}
    result = {}
    for document in (r for r in rows if r["kind"]=="document"):
        i = document["i"]
        if hashes[document["name"]] != document["token_sha256"] or i not in complete:
            raise ValueError("changed or incomplete document")
        tokens = [r for r in rows if r["kind"]=="token" and r["i"]==i]
        estimates = {}
        selections = {arm:sorted((r for r in tokens if r["arm"]==arm), key=lambda r:r["j"])
                      for arm in document["arms"]}
        full = selections["full4"]
        if [r["j"] for r in full] != list(range(63)) or any(abs(r["kl"])>1e-6 for r in full):
            raise ValueError("invalid dense reference")
        first = setup["warmup"]
        baseline_ms = median(r["ms"] for r in full[first:])
        for arm, path_rows in selections.items():
            if ([(r["j"],r["label"]) for r in path_rows] != [(r["j"],r["label"]) for r in full]
                    or any(r["ms"]<=0 or r["nll"]<0 or r["kl"]<-.00001 for r in path_rows)):
                raise ValueError("mismatched positions or invalid metrics")
            times = sorted(r["ms"] for r in path_rows[first:])
            kl = mean(r["kl"] for r in path_rows)
            excess = mean(r["nll"]-t["nll"] for r,t in zip(path_rows,full))
            speedup = baseline_ms/median(times)
            estimates[arm] = dict(kl=kl,nll=mean(r["nll"] for r in path_rows),nll_excess=excess,
                                  top_agreement=mean(r["top"]==t["top"] for r,t in zip(path_rows,full)),
                                  timed_steps=len(times),median_ms=median(times),p25_ms=times[len(times)//4],
                                  p75_ms=times[3*len(times)//4],speedup=speedup,
                                  passed=(kl<=.02 and excess<=.05 and speedup>=1.20))
        result[i] = dict(name=document["name"],seconds=complete[i],arms=estimates)
    if len(result) != len(complete) or len(complete) not in (1,2):
        raise ValueError("unfinished books")
    return dict(checks=checks,total_seconds=rows[-1]["seconds"],books=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("reference",type=Path)
    args = parser.parse_args()
    print(json.dumps(main(args.path,args.reference), indent=2))
