"""Recompute end-to-end speed and numerical equivalence at the same active positions."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read
from observable_history_report import audit_control, paired_scores


def report(raw, previous, ranking, prices):
    trace,oracle=read(raw),read(ranking)
    prior=[json.loads(line) for line in previous.read_text().splitlines()]
    price=json.loads(prices.read_text())
    if not (trace[0]["revision"]==oracle[0]["revision"]==prior[0]["revision"]==price["revision"] and
            trace[-1]["seconds"]<=230):
        raise ValueError("unmatched model or budget")
    result=dict(revision=trace[0]["revision"],seconds=trace[-1]["seconds"],check=trace[0]["check"],books={})
    if "reason" in trace[-1]:
        result["stop"]=trace[-1]["reason"]
        return result
    source={r["name"]:r for r in oracle if r["kind"]=="document"}
    ids={r["i"]:r["indices"]["mass"] for r in oracle if r["kind"]=="ranking"}
    controls={(r["i"],r["arm"]):r for r in prior if r["kind"]=="arm"}
    elapsed_first=0.
    for doc in (r for r in trace if r["kind"]=="document"):
        i,name=doc["i"],doc["name"]
        if any(doc[k]!=source[name][k] for k in ("labels","char_offset","token_sha256")):
            raise ValueError("document or targets differ")
        local=[r for r in trace if r.get("i")==i]
        arms={r["arm"]:r for r in local if r["kind"]=="arm"}
        ordered=(("native","three","separate","fixed","greedy") if not i else
                 ("native","greedy","separate","fixed","three"))
        if tuple(arms)!=ordered or tuple(doc["arms"])!=ordered:
            raise ValueError("incomplete comparison")
        scores={}
        for a,row in arms.items():
            s=paired_scores(row,arms["native"])
            if a in ("native","three","separate"):
                audit_control(s,row,controls[i,"mass" if a=="separate" else a])
            seconds=row["total_s"]
            if len(row["ms"])!=63:
                raise ValueError("missing token clock")
            s.update(total_s=seconds,build_s=row["build_s"],steady_s=seconds-row["decode_s"]+63*median(row["ms"][7:])/1000,
                     cache_gib=row["cache_bytes"]/2**30,peak_gib=row["peak_bytes"]/2**30,
                     speed_vs_three=arms["three"]["total_s"]/seconds,speed_vs_four=arms["native"]["total_s"]/seconds,
                     speed_vs_separate=arms["separate"]["total_s"]/seconds)
            if a in ("separate","fixed","greedy"):
                meta=row["refresh"]
                if meta["block_ids"]!=ids[i]:
                    raise ValueError("different support")
                s.update(groups=meta["groups"],runs=meta["runs"],ranking_device_s=meta["ranking_device_s"],
                         sparse_stage_s=meta["sparse_stage_s"])
            if a in ("fixed","greedy"):
                comp=next(r for r in local if r["kind"]=="equivalence" and r["arm"]==a)
                if len(comp["token_kl"])!=64:
                    raise ValueError("incomplete direct comparison")
                kl=mean(comp["token_kl"][1:])
                matches=sum(x==y for x,y in zip(arms["separate"]["top"][1:],row["top"][1:],strict=True))
                plan=price["books"][name]["cases"]["measured"]["gap512" if a=="fixed" else "greedy"]
                if comp["top_matches"]!=matches or plan["spans"]!=meta["spans"]:
                    raise ValueError("different plan or distribution audit")
                s.update(kl_vs_separate=kl,top_matches_separate=matches,equivalent=kl<=.001 and matches>=60,
                         estimate_s=plan["model_total_s"])
                s["eligible"]=s["passes"] and s["equivalent"] and s["speed_vs_three"]>=1.1 and s["speed_vs_four"]>=1.3 and s["speed_vs_separate"]>=1.05
            scores[a]=s
        elapsed=next(r["seconds"] for r in local if r["kind"]=="document_complete")
        if not i:
            elapsed_first=elapsed
        result["books"][name]=dict(arms=scores,seconds=elapsed,greedy_speed_vs_fixed=scores["fixed"]["total_s"]/scores["greedy"]["total_s"])
    if len(result["books"])!=(1 if elapsed_first>110 else 2):
        raise ValueError("missing second book")
    result["qualifying"]=[a for a in ("fixed","greedy") if len(result["books"])==2 and
                          all(b["arms"][a]["eligible"] for b in result["books"].values())]
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for path in ("raw","previous","ranking","prices"):
        parser.add_argument(path,type=Path)
    print(json.dumps(report(**vars(parser.parse_args())),indent=2))
