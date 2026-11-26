"""Validate matched natural decode measurements and summarize each prompt separately."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def read_rows(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[0]["kind"]!="setup" or rows[-1]["kind"]!="complete":
        raise ValueError(f"incomplete capture: {path}")
    return rows


def summarize(path):
    raw = read_rows(path)
    setup = raw[0]
    arms = setup["arms"]
    warmup = setup["warmup"]
    documents = {r["i"]:r for r in raw if r["kind"]=="document"}
    completed = {r["i"]:r["seconds"] for r in raw if r["kind"]=="document_complete"}
    if not documents or documents.keys()!=completed.keys() or len(arms)!=len(set(arms)):
        raise ValueError("incomplete documents or duplicate arms")
    schedules = setup.get("schedules",{})
    visits = {}
    for arm,plan in schedules.items():
        if len(plan)!=96 or any(a not in ("complete","select","sparse") for a in plan) or "sparse" in plan[:24]:
            raise ValueError("invalid read schedule")
        visits[arm] = dict(global_visits=sum(a!="sparse" for a in plan),support_updates=plan.count("select"))
    books = {}
    for i,doc in documents.items():
        records = [r for r in raw if r["kind"]=="token" and r["i"]==i]
        if set(doc["arms"])!=set(arms) or len(records)!=len(arms)*setup["observations"]:
            raise ValueError("missing tokens or arms")
        by_arm = {a:sorted((r for r in records if r["arm"]==a),key=lambda r:r["j"]) for a in arms}
        full = by_arm["full4"]
        if ([r["j"] for r in full]!=list(range(setup["observations"]))
                or any(abs(r["kl"])>.00001 for r in full)):
            raise ValueError("invalid full-depth teacher")
        full_ms = median(r["ms"] for r in full[warmup:])
        results = {}
        for arm,tokens in by_arm.items():
            if ([(r["j"],r["label"]) for r in tokens]!=[(r["j"],r["label"]) for r in full]
                    or any(not(r["ms"]>0 and r["nll"]>=0 and r["kl"]>-.00001) for r in tokens)):
                raise ValueError("mismatched positions or invalid metrics")
            times = sorted(r["ms"] for r in tokens[warmup:])
            ms = median(times)
            kl = mean(r["kl"] for r in tokens)
            excess = mean(r["nll"]-t["nll"] for r,t in zip(tokens,full))
            results[arm] = dict(kl=kl,nll=mean(r["nll"] for r in tokens),nll_excess=excess,
                top_agreement=mean(r["top"]==t["top"] for r,t in zip(tokens,full)),
                timed=len(times),median_ms=ms,q25_ms=times[len(times)//4],q75_ms=times[len(times)*3//4],
                speedup=full_ms/ms,passed=kl<=.02 and excess<=.05 and full_ms/ms>=1.3)
        books[doc["name"]] = dict(seconds=completed[i],results=results)
    return dict(revision=setup["revision"],seconds=raw[-1]["seconds"],visits=visits,books=books)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    args=p.parse_args()
    print(json.dumps(summarize(args.path),indent=2))
