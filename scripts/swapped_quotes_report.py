"""Check the authentic-quote controls and the effect of four answer substitutions."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read
from paired_retrieval_report import summarize


def report(raw, original, reference):
    rows = read(raw)
    setup = rows[0]
    source = json.loads(original.read_text())
    old = {(r["arm"],r["query"]):r for r in read(reference) if r["kind"]=="answer" and r["context"]==0}
    qs = [q for q in source["queries"] if q["source"]==0 and q["pair"]<2]
    if (setup["questions_hash"]!=hashlib.sha256(original.read_bytes()).hexdigest() or len(qs)!=4
            or setup["positions"]!=sorted(q["position"] for q in qs) or rows[-1]["seconds"]>235):
        raise ValueError("different counterfactual or resource budget")
    arms = {}
    original_matches = {}
    for pair in (r for r in rows if r["kind"]=="paired"):
        a = pair["arm"]
        records = {r["swap"]:r for r in rows if r["kind"]=="answer" and r["arm"]==a}
        check = summarize(records,qs)
        if check!=pair["queries"]:
            raise ValueError("per-question effects disagree")
        for q in qs:
            first = records[0]["responses"][q["id"]]
            if (first["gold"],first["foil"])!=(q["gold"],q["foil"]):
                raise ValueError("original reference words differ")
        arms[a] = dict(reversals=sum(v["reverses"] for v in check.values()), queries=check,
                       mean_margin=mean(v["mean_margin"] for v in check.values()),
                       free_correct=sum(v["free_correct"] for v in check.values()))
        if a in ("dense","native"):
            old_arm = "full4" if a=="dense" else "shared4096"
            matches = 0
            delta = {}
            for q,r in records[0]["responses"].items():
                v = old[old_arm,q]
                before = v["gold_logp"]-v["foil_logp"]
                matches += (r["margin"]>0)==(before>0)
                delta[q] = r["margin"]-before
            audit = next(r for r in rows if r["kind"]=="original_control" and r["arm"]==a)
            if audit["choices_match"]!=(matches==4) or any(abs(audit["margin_difference"][q]-v)>1e-6 for q,v in delta.items()):
                raise ValueError("baseline cross-check differs")
            original_matches[a] = matches
            arms[a]["max_original_margin_diff"] = max(map(abs,delta.values()))
    gate = next(r for r in rows if r["kind"]=="gate")
    common = [q["id"] for q in qs if all(arms[a]["queries"][q["id"]]["reverses"] for a in ("native","dense"))]
    reason = ("did not reproduce original choices" if min(original_matches.values())!=4 else
              "fewer than three jointly reversible questions" if len(common)<3 else
              "reference time" if gate["reference_s"]>95 else None)
    if (gate["common"]!=common or gate["reason"]!=reason or reason and
            (set(arms)!={"dense","native"} or rows[-1]["reason"]!=reason)):
        raise ValueError("query or stop set mismatch")
    for row in (r for r in rows if r["kind"]=="retention"):
        a = arms[row["arm"]]
        ratio = sum(a["queries"][q]["mean_margin"] for q in common)/sum(
            arms["native"]["queries"][q]["mean_margin"] for q in common)
        keep = all(a["queries"][q]["reverses"] for q in common) and ratio>=.8
        if keep!=row["retains"]:
            raise ValueError("retention gate mismatch")
        a.update(retains=keep, reference_margin_fraction=ratio)
    return dict(revision=setup["revision"], seconds=rows[-1]["seconds"], control_seconds=gate["reference_s"],
                common=common, end_reason=rows[-1]["reason"], original_matches=original_matches, arms=arms)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","original","reference"):
        p.add_argument(key,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
