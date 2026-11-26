"""Validate the matched cache-layout comparison and compute speed against the faster dense arm."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def summarize(path, original):
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    old = [json.loads(line) for line in original.read_text().splitlines()]
    setup = raw[0]
    if old[-1]["kind"]!="complete" or raw[-1]["kind"]!="complete" or setup["revision"]!=old[0]["revision"]:
        raise ValueError("incomplete or changed experiment")
    books = {r["name"]:r for r in old if r["kind"]=="document"}
    if setup["token_sha256"]!=books[setup["name"]]["token_sha256"]:
        raise ValueError("book mismatch")
    old_tokens = {(r["arm"],r["j"]):r for r in old if r["kind"]=="token" and r["i"]==0}
    estimates = {}
    for arm,layout in setup["arms"]:
        samples = [r for r in raw if r.get("arm")==arm and r.get("layout")==layout]
        times = sorted((r for r in samples if r["kind"]=="token"),key=lambda r:r["j"])
        quality = sorted((r for r in samples if r["kind"]=="quality"),key=lambda r:r["j"])
        for table in (times,quality):
            if [r["j"] for r in table] != list(range(setup["positions"])):
                raise ValueError("mismatched or missing positions")
        if layout=="slice":
            for q in quality:
                prev = old_tokens[arm,q["j"]]
                if (q["top"]!=prev["top"] or q["label"]!=prev["label"] or abs(q["nll"]-prev["nll"])>.0001
                        or abs(q["kl_teacher"]-prev["kl"])>.0001):
                    raise ValueError("original quality did not replicate")
        ms = sorted(r["ms"] for r in times[setup["warmup"]:])
        estimates.setdefault(arm,{})[layout] = dict(median_ms=median(ms),q25_ms=ms[len(ms)//4],
              q75_ms=ms[3*len(ms)//4],mean_kl_teacher=mean(r["kl_teacher"] for r in quality),
              max_kl_layout=max(r["kl_layout"] for r in quality),mean_kl_layout=mean(r["kl_layout"] for r in quality),
              same_layout_top=mean(r["top"]==r["same_top"] for r in quality),nll=mean(r["nll"] for r in quality))
    fastest = {arm:min(row["median_ms"] for row in pair.values()) for arm,pair in estimates.items()}
    return dict(revision=setup["revision"],name=setup["name"],seconds=raw[-1]["seconds"],results=estimates,
                fastest_dense_speed={arm:fastest["full4"]/t for arm,t in fastest.items()},
                layout_speed={arm:pair["slice"]["median_ms"]/pair["padded"]["median_ms"] for arm,pair in estimates.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("original",type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.path,args.original),indent=2))
