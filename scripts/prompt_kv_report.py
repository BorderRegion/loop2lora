"""Attribute long-prompt quality recovery to the real late keys, values and third prefill pass."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(raw, reference):
    run, previous = read(raw), read(reference)
    if run[0]["revision"]!=previous[0]["revision"] or run[0]["prefix"]!=previous[0]["prefix"]:
        raise ValueError("different model or prefix length")
    docs = {r["name"]:r for r in previous if r["kind"]=="document"}
    books = {}
    for doc in (r for r in run if r["kind"]=="document"):
        i = doc["i"]
        old = docs[doc["name"]]
        if doc["token_sha256"]!=old["token_sha256"] or doc["checked_greedy"]!=old["output"][:3]:
            raise ValueError("model or token history mismatch")
        first_check = next(r for r in run if r["kind"]=="first_check" and r["i"]==i)
        if first_check["kl"]>.005:
            raise ValueError("failed single-word reconstruction")
        paths = {a:[r for r in run if r["kind"]=="token" and r["i"]==i and r["arm"]==a] for a in run[0]["arms"]}
        teacher = paths["native"]
        if len(teacher)!=64 or [r["j"] for r in teacher]!=list(range(64)) or any(abs(r["kl"])>1e-6 for r in teacher):
            raise ValueError("incomplete native target")
        arms = {}
        for arm, rows in paths.items():
            if [(r["j"],r["label"]) for r in rows]!=[(r["j"],r["label"]) for r in teacher]:
                raise ValueError("target IDs changed across interventions")
            by_part={}
            for part,idx in (("first",slice(1)),("following",slice(1,None))):
                group, target = rows[idx], teacher[idx]
                by_part[part]=dict(kl=mean(r["kl"] for r in group),
                                   nll_excess=mean(r["nll"]-t["nll"] for r,t in zip(group,target,strict=True)),
                                   top_matches=sum(r["top"]==t["top"] for r,t in zip(group,target,strict=True)))
            arms[arm]=by_part
        base=arms["two"]["following"]["kl"]
        for parts in arms.values():
            parts["recovered_following"]=(base-parts["following"]["kl"])/base if base>1e-8 else None
        eligible=[a for a in ("two","true_keys","true_values")
                  if arms[a]["following"]["kl"]<=.02 and arms[a]["following"]["nll_excess"]<=.05
                  and (a=="two" or arms[a]["recovered_following"]>=.7)]
        seconds=next(r["seconds"] for r in run if r["kind"]=="document_complete" and r["i"]==i)
        books[doc["name"]]=dict(first_replay=first_check,arms=arms,eligible=eligible,seconds=seconds)
    elapsed=[b["seconds"] for b in books.values()]
    if (len(books)==1 and elapsed[0]<=80) or run[-1]["seconds"]>165:
        raise ValueError("resource protocol mismatch")
    both=sorted(set.intersection(*(set(b["eligible"]) for b in books.values()))) if len(books)==2 else []
    return dict(revision=run[0]["revision"],books=books,eligible_on_both=both,seconds=run[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
