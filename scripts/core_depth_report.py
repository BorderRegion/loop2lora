"""Verify the 32K depth controls and compare them with the earlier wide four-loop decoder."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[0]["kind"]!="setup" or rows[-1]["kind"]!="complete":
        raise ValueError("incomplete experiment")
    return rows


def report(raw,wide):
    measured,old=read(raw),read(wide)
    if measured[0]["revision"]!=old[0]["revision"]:
        raise ValueError("different model")
    books={}
    for doc in (r for r in measured if r["kind"]=="document"):
        i=doc["i"]
        prior=next(r for r in old if r["kind"]=="document" and r["i"]==i)
        if doc["token_sha256"]!=prior["token_sha256"]:
            raise ValueError("different contexts")
        rows=[r for r in measured if r["kind"]=="token" and r["i"]==i]
        teacher=[r for r in rows if r["arm"]=="full4"]
        controls=[r for r in old if r["kind"]=="token" and r["i"]==i and r["arm"]=="shared4096"]
        dense=[r for r in old if r["kind"]=="token" and r["i"]==i and r["arm"]=="full4"]
        if len(teacher)!=63 or len(controls)!=63 or len(dense)!=63:
            raise ValueError("missing reference")
        if any((r["top"],r["nll"],r["label"])!=(t["top"],t["nll"],t["label"]) for r,t in zip(teacher,dense)):
            raise ValueError("dense trace differs from E043")
        outcome={}
        for arm in [*doc["arms"],"shared4096_previous"]:
            tokens=controls if arm=="shared4096_previous" else [r for r in rows if r["arm"]==arm]
            if [(r["j"],r["label"]) for r in tokens]!=[(t["j"],t["label"]) for t in teacher]:
                raise ValueError("different labels or positions")
            kl=mean(r["kl"] for r in tokens)
            nll=mean(r["nll"] for r in tokens)
            ms=median(r["ms"] for r in tokens[7:])
            if arm!="shared4096_previous":
                stored=next(r for r in measured if r["kind"]=="arm_complete" and r["arm"]==arm and r["i"]==i)
                if (kl,nll,ms)!=(stored["kl"],stored["nll"],stored["median_ms"]):
                    raise ValueError("inconsistent online summary")
            outcome[arm]=dict(kl=kl,nll=nll,nll_excess=mean(r["nll"]-t["nll"] for r,t in zip(tokens,teacher)),
                              top_agreement=mean(r["top"]==t["top"] for r,t in zip(tokens,teacher)),
                              median_ms=ms,speed_to_full4=median(r["ms"] for r in teacher[7:])/ms,
                              speed_to_previous_wide=median(r["ms"] for r in controls[7:])/ms)
        books[doc["name"]]=outcome
    decision=next(r for r in measured if r["kind"]=="decision")
    first=next(iter(books.values()))
    base=first["shared3"]
    keep=[a for a in ("zero_middle","hold_middle") if first[a]["kl"]<=.8*min(base["kl"],decision["native3_kl"])
          and first[a]["median_ms"]<=1.05*base["median_ms"] and first[a]["nll"]<=base["nll"]+.02]
    if keep!=decision["second_book_interventions"]:
        raise ValueError("online replication gate differed")
    return dict(revision=measured[0]["revision"],seconds=measured[-1]["seconds"],decision=decision,books=books)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("wide",type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.raw,a.wide),indent=2))
