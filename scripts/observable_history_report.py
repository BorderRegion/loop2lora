"""Audit the attainable KL from true deep differences at each prespecified channel budget."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


MODES=("svd","unrot","kq","visible","future")
PREFIX_MODES=("svd","unrot","visible")


def paired_scores(row,teacher):
    if any(len(row[k])!=64 for k in ("nll","token_kl","top")):
        raise ValueError("incomplete continuation")
    kl=mean(row["token_kl"][1:])
    nll=mean(x-y for x,y in zip(row["nll"][1:],teacher["nll"][1:],strict=True))
    if abs(kl-row["kl"])>1e-5 or abs(nll-row["nll_excess"])>1e-5:
        raise ValueError("metric does not match per-token records")
    return dict(kl=kl,nll_excess=nll,first_kl=row["token_kl"][0],top_matches=sum(
        x==y for x,y in zip(row["top"][1:],teacher["top"][1:],strict=True)),passes=kl<=.02 and nll<=.05)


def audit_control(scores,row,expected):
    diff=max(abs(x-y) for x,y in zip(row["nll"],expected["nll"],strict=True))
    if diff>.02 or abs(scores["kl"]-expected["kl"])>.001:
        raise ValueError("independent native control differs")
    scores["max_control_nll_diff"]=diff


def report(raw,reference):
    trace,baseline=read(raw),read(reference)
    if (trace[0]["revision"]!=baseline[0]["revision"] or trace[0]["prefix"]!=baseline[0]["prefix"]
        or tuple(trace[0]["modes"])!=MODES or trace[0]["max_rank"]!=32):
        raise ValueError("different model or layout")
    originals={r["name"]:r for r in baseline if r["kind"]=="document"}
    paths={(r["i"],r["arm"]):r for r in baseline if r["kind"]=="arm"}
    add32=next(r["add32"] for r in trace if r["kind"]=="rank_decision")
    ranks=(16,32) if add32 else (16,)
    schedule=["native","three","two","mean",*(f"{m}_{r}" for r in ranks for m in MODES)]
    common=set(schedule[4:])
    books={}
    for doc in (r for r in trace if r["kind"]=="document"):
        i,name=doc["i"],doc["name"]
        if any(doc[k]!=originals[name][k] for k in ("labels","char_offset","token_sha256")):
            raise ValueError("different text or labels")
        local=[r for r in trace if r.get("i")==i]
        arms={r["arm"]:r for r in local if r["kind"]=="arm"}
        if list(arms)!=schedule:
            raise ValueError("missing equal-width arm")
        stats={a:paired_scores(row,arms["native"]) for a,row in arms.items()}
        for a in ("native","three","two"):
            audit_control(stats[a],arms[a],paths[i,a])
        if not i and add32==any(stats[m+"_16"]["passes"] for m in PREFIX_MODES):
            raise ValueError("incorrect width decision")
        common.intersection_update(a for a,s in stats.items() if s["passes"])
        geometry=next(r for r in local if r["kind"]=="geometry")
        entries=geometry["basis_metric_by_layer"]
        if (geometry["prompt_count"]!=128 or geometry["future_count"]!=128 or len(entries)!=240
            or len({(r["layer"],r["component"],r["mode"]) for r in entries})!=240):
            raise ValueError("incomplete geometry")
        energy={m:{c:{r:mean(v["retained"][str(r)] for v in entries if v["component"]==j and v["mode"]==m)
                         for r in ranks} for j,c in enumerate(("key","value"))} for m in MODES}
        elapsed=next(r["seconds"] for r in local if r["kind"]=="document_complete")
        books[name]=dict(arms=stats,fraction_in_own_basis_metric=energy,seconds=elapsed)
    if len(books)!=(1 if next(iter(books.values()))["seconds"]>185 else 2) or trace[-1]["seconds"]>345:
        raise ValueError("resource agreement violated")
    accepted=sorted(common) if len(books)==2 else []
    return dict(revision=trace[0]["revision"],books=books,add32=add32,achievable=accepted,
                prompt_geometry_achievable=[a for a in accepted if a.split("_")[0] in PREFIX_MODES],
                seconds=trace[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
