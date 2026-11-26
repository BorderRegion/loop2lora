"""Audit independent speed and quality, including the prospectively specified first-book stop."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read
from observable_history_report import audit_control, paired_scores


def report(raw, reference, gate, manifest):
    trace,ref=read(raw),read(reference)
    source=json.loads(gate.read_text())
    panel=json.loads(manifest.read_text())
    if not (trace[0]["revision"]==ref[0]["revision"]==source["revision"] and trace[0]["prefix"]==ref[0]["prefix"]
            and trace[0]["keep"]==8192 and trace[0]["gap"]==512 and trace[0]["seed"]==panel["seed"]==76001
            and "fixed" in source["qualifying"] and trace[-1]["seconds"]<=265):
        raise ValueError("wrong cohort, rule or budget")
    reports={r["name"]:r for r in ref if r["kind"]=="document"}
    names=list(reports)
    if set(names)&set(source["books"]) or set(names)!={r["name"] for r in panel["books"]}:
        raise ValueError("cohort not disjoint")
    result=dict(revision=trace[0]["revision"],check=trace[0]["check"],seconds=trace[-1]["seconds"],books={})
    if "reason" in trace[-1]:
        result["stop"]=trace[-1]["reason"]
        return result
    original={(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    cumulative=0
    stopped=False
    for doc in (r for r in trace if r["kind"]=="document"):
        i,name=doc["i"],doc["name"]
        if stopped or names[i]!=name or any(doc[k]!=reports[name][k] for k in ("labels","char_offset","token_sha256")):
            raise ValueError("unauthorized continuation or different input")
        local=[r for r in trace if r.get("i")==i]
        arms={r["arm"]:r for r in local if r["kind"]=="arm"}
        if tuple(doc["arms"])!=tuple(arms) or set(arms)!={"native","three","separate","fixed"}:
            raise ValueError("incomplete request")
        scores={}
        for a,row in arms.items():
            s=paired_scores(row,arms["native"])
            if a in ("native","three"):
                audit_control(s,row,original[i,a])
            if len(row["ms"])!=63:
                raise ValueError("missing clock")
            sec=row["total_s"]
            s.update(total_s=sec,build_s=row["build_s"],steady_s=sec-row["decode_s"]+63*median(row["ms"][7:])/1000,
                     speed_vs_three=arms["three"]["total_s"]/sec,speed_vs_four=arms["native"]["total_s"]/sec,
                     speed_vs_separate=arms["separate"]["total_s"]/sec,cache_gib=row["cache_bytes"]/2**30)
            if a in ("separate","fixed"):
                meta=row["refresh"]
                if meta["block_ids"]!=arms["fixed"]["refresh"]["block_ids"] or len(set(meta["block_ids"]))*64!=8192:
                    raise ValueError("different history rows")
                s.update(groups=meta["groups"],sparse_stage_s=meta["sparse_stage_s"],ranking_device_s=meta["ranking_device_s"])
            scores[a]=s
        comp=next(r for r in local if r["kind"]=="equivalence")
        matches=sum(a==b for a,b in zip(arms["fixed"]["top"][1:],arms["separate"]["top"][1:],strict=True))
        if len(comp["token_kl"])!=64 or comp["top_matches"]!=matches:
            raise ValueError("bad direct comparison")
        fixed=scores["fixed"]
        fixed.update(kl_vs_separate=mean(comp["token_kl"][1:]),top_matches_separate=matches)
        fixed["equivalent"]=fixed["kl_vs_separate"]<=.001 and matches>=60
        fixed["meets_latency"]=fixed["speed_vs_three"]>=1.1 and fixed["speed_vs_four"]>=1.3 and fixed["speed_vs_separate"]>=1.05
        fixed["eligible"]=fixed["passes"] and fixed["equivalent"] and fixed["meets_latency"]
        deadline=min(scores["three"]["total_s"]/1.1,scores["native"]["total_s"]/1.3)
        fixed["seconds_left_for_quality_repair"]=deadline-fixed["total_s"]
        fixed["relative_kl_reduction_needed"]=max(0.,1-.02/max(fixed["kl"],1e-12))
        end=next(r for r in local if r["kind"]=="document_complete")
        elapsed=end["seconds"]
        cumulative+=elapsed
        qstop=i==0 and (fixed["kl"]>.04 or fixed["nll_excess"]>.12)
        bound=i==0 and elapsed>96 or i==1 and cumulative>180
        if end["quality_stop"]!=qstop or end["resource_stop"]!=bound:
            raise ValueError("incorrect decision to stop")
        stopped=qstop or bound
        result["books"][name]=dict(arms=scores,seconds=elapsed,quality_stop=qstop,resource_stop=bound)
    if not stopped and len(result["books"])!=3:
        raise ValueError("missing mandatory evaluation")
    result["untested"]=[n for n in names if n not in result["books"]]
    result["all_three_pass"]=len(result["books"])==3 and all(b["arms"]["fixed"]["eligible"] for b in result["books"].values())
    if len(result["books"])==3:
        times={a:0. for a in ("native","three","chosen")}
        choice={}
        for name,b in result["books"].items():
            arms=b["arms"]
            viable=[a for a in ("three","fixed") if arms[a]["passes"]]
            if not viable:
                raise ValueError("no quality-matched fallback")
            chosen=min(viable,key=lambda a:arms[a]["total_s"])
            choice[name]=chosen
            times["chosen"]+=arms[chosen]["total_s"]
            for a in ("native","three"):
                times[a]+=arms[a]["total_s"]
        result["clairvoyant_whole_request_choice"]=dict(selected=choice,total_s=times,
                speed_vs_three=times["three"]/times["chosen"],speed_vs_four=times["native"]/times["chosen"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference","gate","manifest"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
