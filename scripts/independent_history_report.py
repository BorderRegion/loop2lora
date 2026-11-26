"""Audit the prospective quality gates on new natural text and swapped-answer prompts."""

import argparse
import json
from pathlib import Path

from report import report


def natural(path,rows):
    result = {}
    for corpus in ("wiki","pg19"):
        docs = [r for r in rows if r["kind"]=="document" and r["corpus"]==corpus]
        if sorted(r["i"] for r in docs)!=list(range(8)) or len({r["token_sha256"] for r in docs})!=8:
            raise ValueError("incomplete natural panel")
        arms = report(path,"paired_unit",corpus)
        if set(arms)!=set(rows[0]["arms"])|{"native3","native4"}:
            raise ValueError("incomplete natural arms")
        best = min((a for a in rows[0]["arms"] if a!="paired_unit"),key=lambda a:arms[a]["kl"])
        lower = 1-arms["paired_unit"]["kl"]/arms[best]["kl"]
        nll_cost = arms["paired_unit"]["nll"]-arms["native4"]["nll"]
        result[corpus] = dict(arms=arms,best_equal_read_control=best,relative_kl_reduction=lower,
                              nll_cost_vs_native4=nll_cost,passed=lower>=.15 and nll_cost<=.05)
    return dict(corpora=result,passed=all(v["passed"] for v in result.values()))


def retrieval(rows):
    gate, = [r for r in rows if r["kind"]=="native_gate"]
    prompts = [r for r in rows if r["kind"]=="prompt"]
    panel = [(i,v) for i in range(8) for v in range(2)]
    if sorted((r["i"],r["variant"]) for r in prompts)!=panel or len({r["token_sha256"] for r in prompts})!=16:
        raise ValueError("invalid retrieval prompts")
    arms = ["native3","native4"]
    if gate["native_pairs"]>=gate["threshold"]:
        arms.extend(rows[0]["arms"])
    scores = {}
    for a in arms:
        rs = [r for r in rows if r["kind"]=="answer" and r["arm"]==a]
        if sorted((r["i"],r["variant"]) for r in rs)!=panel:
            raise ValueError("incomplete retrieval scores")
        wins = {(r["i"],r["variant"]):r["correct"] for r in rs}
        pairs = [i for i in range(8) if wins[i,0] and wins[i,1]]
        scores[a] = dict(correct=sum(wins.values()),free_correct=sum(r["free_correct"] for r in rs),
                         both_correct=len(pairs),pair_ids=pairs)
    if scores["native4"]["both_correct"]!=gate["native_pairs"]:
        raise ValueError("invalid native eligibility gate")
    passed = (scores["paired_unit"]["both_correct"]>=gate["native_pairs"]-1) if "paired_unit" in scores else None
    return dict(arms=scores,eligible=gate["native_pairs"]>=gate["threshold"],passed=passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    path=p.parse_args().raw
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"]!="complete":
        raise ValueError("unfinished measurement")
    summary = natural(path,rows) if rows[0]["task"]=="text" else retrieval(rows)
    print(json.dumps(summary,indent=2,allow_nan=False))
