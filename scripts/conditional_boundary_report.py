"""Recompute natural-token error, paired retrieval, and the predeclared low-rank control decision."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


MODES = ("12", "14", "134", "fixed", "local")


def report(raw, questions, answers):
    log, previous = read(raw), read(answers)
    spec = json.loads(questions.read_text())
    s = log[0]
    if (s["revision"] != spec["revision"] or previous[0]["revision"] != s["revision"] or
            s["questions_sha256"] != hashlib.sha256(questions.read_bytes()).hexdigest() or
            (s["prefix"], s["natural"], s["rank"], s["positions"], s["steps"]) != (32704,10,32,2048,12) or
            s["cpu_error"] > 1e-10 or log[-1]["seconds"] > 245):
        raise ValueError("experiment geometry, inputs or resource record changed")
    docs = [v for v in log if v["kind"] == "document"]
    ends = [v for v in log if v["kind"] == "document_complete"]
    if (len(docs) not in (1,2) or [v["i"] for v in docs] != list(range(len(docs))) or
            [v["i"] for v in ends] != list(range(len(docs))) or (ends[0]["seconds"] > 115) != (len(docs) == 1)):
        raise ValueError("wrong book order or resource cutoff")
    refs = {(v["i"],v["swap"],v["query"]):v["arms"]["full"] for v in previous if v["kind"]=="answer"}
    output = {}
    for doc in docs:
        i, name = doc["i"], doc["name"]
        book, picks = spec["books"][i], s["picks"][i]
        if name != book["name"] or doc["token_sha256"] != book["token_sha256"]:
            raise ValueError("different document")
        material = [r for r in log if r["kind"] == "material" and r["i"]==i]
        if [r["hash"] for r in material] != book["variants"]:
            raise ValueError("incorrect intervention")
        rows = [r for r in log if r["kind"] == "word" and r["i"] == i]
        expected = [(0, "natural", j) for j in range(s["natural"])] + [(v, q, 28) for v in (0,1) for q in picks]
        arms = {}
        raw_by_mode = {}
        for mode in MODES:
            chosen = [r for r in rows if r["mode"] == mode]
            keyed = {(r["swap"], r["sample"], r["j"]): r for r in chosen}
            if len(keyed) != len(chosen) or set(keyed) != set(expected):
                raise ValueError("missing control or position")
            raw_by_mode[mode] = keyed
            nat, qa = [r for r in chosen if r["sample"]=="natural"], [r for r in chosen if r["sample"]!="natural"]
            for r in qa:
                old = refs[i, r["swap"], r["sample"]]
                if (old["top"] != r["teacher_top"] or abs(old["margin"]-r["teacher_margin"])>1e-4 or
                        old["gold"] != r["label"] or old["foil"] != r["foil"]):
                    raise ValueError("packed teacher or question changed")
            stats = dict(natural_kl=mean(r["kl"] for r in nat), natural_nll_change=mean(r["nll"]-r["teacher_nll"] for r in nat),
                         natural_top_matches=sum(r["top"]==r["teacher_top"] for r in nat),
                         decision_kl=mean(r["kl"] for r in qa),
                         reversals=[q for q in picks if all(keyed[v,q,28]["margin"]>0 for v in (0,1))],
                         signed_margins={q:[keyed[v,q,28]["margin"] for v in (0,1)] for q in picks})
            if mode in ("fixed", "local"):
                for r in chosen:
                    if (len(r["trace"])!=s["steps"]+1 or len(r["coefficients"])!=r["rank"] or
                            r["rank"]>s["rank"] or len(set(r["donor_positions"]))!=s["rank"] or
                            r["top"]!=r["fixed_top"] or abs(r["kl"]-min(r["trace"]))>.001 or
                            abs(r["trace"][0]-min(r["controls"][a]["kl"] for a in ("zero","projection")))>.001):
                        raise ValueError("invalid fitted or materialized endpoint")
                stats["same_history_control_kl"] = {
                    a:{k:mean(r["controls"][a]["kl"] for r in subset) for k,subset in (("natural",nat),("decision",qa))}
                    for a in ("zero","nearest","projection","true_h3")}
                stats["mean_gain_last_four_trials"] = {
                    k:mean(min(r["trace"][:-4])-min(r["trace"]) for r in subset)
                    for k,subset in (("natural",nat),("decision",qa))}
            arms[mode] = stats
        # The natural labels and targets are shared across separate self-written candidate histories.
        for key in expected:
            if len({(raw_by_mode[a][key]["teacher_top"],raw_by_mode[a][key]["label"],
                      raw_by_mode[a][key]["teacher_nll"]) for a in MODES}) != 1:
                raise ValueError("methods compared against different targets")
        for a in ("fixed","local"):
            arm = arms[a]
            arm["natural_recovery_vs_14"] = 1-arm["natural_kl"]/arms["14"]["natural_kl"]
            arm["book_gate"] = (arm["natural_kl"]<=.02 and arm["natural_recovery_vs_14"]>=.70 and
                                len(arm["reversals"])==2 and arm["decision_kl"]<arms["134"]["decision_kl"])
        output[name] = dict(material=material, arms=arms, local_gain_over_fixed={
            k:1-arms["local"][k]/arms["fixed"][k] for k in ("natural_kl","decision_kl")})
    return dict(revision=s["revision"], seconds=log[-1]["seconds"], book_charges=[v["seconds"] for v in ends],
                books=output, complete_panel=len(docs)==2,
                train={a:len(docs)==2 and all(b["arms"][a]["book_gate"] for b in output.values()) for a in ("fixed","local")})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","questions","answers"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.raw,args.questions,args.answers),indent=2,allow_nan=False))
