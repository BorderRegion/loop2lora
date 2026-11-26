"""Verify paired controls and summarize prompt reconstruction on untouched continuations."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def by_arm(run, i, arms):
    paths = {a:[r for r in run if r["kind"]=="token" and (r["i"],r["arm"])==(i,a)] for a in arms}
    native = paths["native"]
    if len(native)!=64 or [r["j"] for r in native]!=list(range(64)) or any(abs(r["kl"])>1e-6 for r in native):
        raise ValueError("native target missing")
    scores = {}
    labels = [r["label"] for r in native]
    for arm, group in paths.items():
        if [r["label"] for r in group]!=labels or [r["j"] for r in group]!=list(range(64)):
            raise ValueError("prediction positions changed")
        result = {}
        for part, ix in (("first",slice(1)),("following",slice(1,None))):
            pairs = list(zip(group[ix],native[ix],strict=True))
            result[part] = dict(kl=mean(r["kl"] for r,_ in pairs),
                                nll_excess=mean(r["nll"]-t["nll"] for r,t in pairs),
                                top_matches=sum(r["top"]==t["top"] for r,t in pairs))
        end = next(r for r in run if r["kind"]=="arm_complete" and (r["i"],r["arm"])==(i,arm))
        if abs(result["following"]["kl"]-end["kl"])>1e-8 or max(end["replay_errors"])>.001:
            raise ValueError("invalid replay or aggregate")
        scores[arm]=result
    return scores


def report(raw, panel, earlier):
    run = read(raw)
    data = json.loads(panel.read_text())
    prior = read(earlier)
    names = [r["name"] for r in sorted(data["books"],key=lambda r:int(r["size"]),reverse=True)[:2]]
    if run[0]["revision"]!=prior[0]["revision"] or set(names)&{r["name"] for r in prior if r["kind"]=="document"}:
        raise ValueError("unexpected model or overlapping long prompts")
    decision=next(r for r in run if r["kind"]=="decision")
    books={}
    for doc in (r for r in run if r["kind"]=="document"):
        i=doc["i"]
        if doc["name"]!=names[i] or max(doc["paired_projection_errors"])>0:
            raise ValueError("incorrect paired projection or document")
        first=next(r for r in run if r["kind"]=="first_check" and r["i"]==i)
        if first["kl"]>.005:
            raise ValueError("invalid first prediction")
        scores=by_arm(run,i,doc["arms"])
        seconds=next(r["seconds"] for r in run if r["kind"]=="document_complete" and r["i"]==i)
        if i==0:
            best=min(("carry","scalar","rank"),key=lambda a:scores[a]["following"]["kl"])
            if decision["chosen"]!=best or decision["stop"]!=(seconds>100 or scores["three"]["following"]["kl"]>.03):
                raise ValueError("replication decision mismatch")
        elif decision["second"]!=doc["arms"]:
            raise ValueError("missing replication controls")
        strongest=min(("cut10","cal_only","single"),key=lambda a:scores[a]["following"]["kl"])
        feasible=[a for a in scores if a!="native" and scores[a]["following"]["kl"]<=.02
                  and scores[a]["following"]["nll_excess"]<=.05]
        improved=[a for a in feasible if a in ("carry","scalar","rank") and
                  scores[a]["following"]["kl"]<=.8*scores[strongest]["following"]["kl"]]
        books[doc["name"]]=dict(arms=scores,first_native_kl=first["kl"],strongest_control=strongest,
                               quality_eligible=feasible,novel_eligible=improved,seconds=seconds)
    if len(books)!=(1 if decision["stop"] else 2) or run[-1]["seconds"]>200:
        raise ValueError("resource or replication mismatch")
    both=sorted(set.intersection(*(set(b["novel_eligible"]) for b in books.values()))) if len(books)==2 else []
    return dict(revision=run[0]["revision"],books=books,decision=decision,eligible_on_both=both,seconds=run[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","panel","earlier"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
