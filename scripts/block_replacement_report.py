"""Verify matched refresh budgets and paired distributions from the block-substitution experiment."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read
from observable_history_report import audit_control, paired_scores


NAMES = ("recent","activity_token","activity_block","mass","drop","replace","deep_replace")


def report(raw, reference, phases):
    trace, ref = read(raw), read(reference)
    setup, base = trace[0],ref[0]
    breakdown=json.loads(phases.read_text())
    n, block, keep = setup["prefix"],setup["block"],setup["keep"]
    if (setup["revision"]!=base["revision"] or setup["revision"]!=breakdown["revision"]
            or n!=base["prefix"] or (block,keep)!=(64,8192)
            or setup["cpu_max_error"]>2e-6 or trace[-1]["kind"]!="complete" or trace[-1]["seconds"]>278):
        raise ValueError("checkpoint, block geometry, budget or resource limit differs")
    docs = {r["name"]:r for r in ref if r["kind"]=="document"}
    controls = {(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    aggregation=mean(v["by_depth_device_s"][2]["aggregate"]*v["control_s"]/v["instrumented_s"]
                     for v in breakdown["books"].values())
    schedule = NAMES
    books = {}
    stop = False
    for doc in (r for r in trace if r["kind"]=="document"):
        i, name = doc["i"],doc["name"]
        if any(doc[k]!=docs[name][k] for k in ("char_offset","labels","token_sha256")):
            raise ValueError("different evaluation inputs")
        local = [r for r in trace if r.get("i")==i]
        rank = next(r for r in local if r["kind"]=="ranking")
        if len(rank["query_positions"])!=16 or max(rank["query_positions"])>=n-1:
            raise ValueError("invalid observation window")
        sets = {}
        for method, selected in rank["indices"].items():
            token = method=="activity_token"
            if not token:
                scores = rank["block_scores"][method]
                if len(scores)!=n//block:
                    raise ValueError("wrong block table")
                interior = set(range(1,len(scores)-1))
                chosen = set(selected) & interior
                if len(chosen)!=keep//block-2 or min(scores[j] for j in chosen)<max(scores[j] for j in interior-chosen):
                    raise ValueError("selected score below rejected score")
            rows = set(selected) if token else {j for b in selected for j in range(b*block,(b+1)*block)}
            if (len(rows)!=keep or min(rows)!=0 or max(rows)!=n-1
                    or not set(range(block)).issubset(rows) or not set(range(n-block,n)).issubset(rows)):
                raise ValueError("unmatched token count or fixed anchors")
            sets[method]=rows
        arms={r["arm"]:r for r in local if r["kind"]=="arm"}
        order=("native","three","two",*schedule)
        if tuple(arms)!=order or tuple(doc["arms"])!=order:
            raise ValueError("wrong adaptive schedule")
        scores={a:paired_scores(r,arms["native"]) for a,r in arms.items()}
        for a in ("native","three","two"):
            audit_control(scores[a],arms[a],controls[i,a])
        best = min((a for a in NAMES[:-2] if a in scores),key=lambda a:scores[a]["kl"])
        gain = 1-scores["replace"]["kl"]/scores[best]["kl"]
        elapsed = next(r["seconds"] for r in local if r["kind"]=="document_complete")
        two,three,four=(controls[i,a]["total_s"] for a in ("two","three","native"))
        allowance = min(three/1.1,four/1.3)-two
        prices={}
        for a,rows in sets.items():
            pair_fraction=sum(j+1 for j in rows)/(n*(n+1)/2)
            linear=three-two-aggregation
            estimate=keep/n*linear+pair_fraction*aggregation
            prices[a]=dict(causal_pair_fraction=pair_fraction,dense_rate_estimated_extra_s=estimate,
                           remaining_selection_and_overhead_s=allowance-estimate)
        books[name] = dict(arms=scores,best_simple=best,replace_kl_gain=gain,
                           rank_times_s=rank["rank_times_s"],seconds=elapsed,
                           allowance_after_two_s=allowance,estimated_prices=prices,
                           row_overlap_with_replace={a:len(s&sets["replace"])/keep for a,s in sets.items()})
        if not i:
            reduced = not (scores["replace"]["passes"] or scores["deep_replace"]["passes"]) and gain<.2
            schedule=tuple(a for a in NAMES if not (reduced and a in ("drop","activity_block")))
            stop=elapsed>128
            dec=next(r for r in trace if r["kind"]=="decision")
            if tuple(dec["second"])!=schedule or dec["stop"]!=stop:
                raise ValueError("conditional schedule differs")
    if len(books)!=(1 if stop else 2):
        raise ValueError("required book not evaluated")
    return dict(revision=setup["revision"],keep=keep,fraction=keep/n,books=books,
                third_aggregation_s=aggregation,seconds=trace[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference","phases"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
