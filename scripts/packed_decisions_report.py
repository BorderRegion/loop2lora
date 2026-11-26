"""Audit paired retrieval, paired latency, and the frozen deployment criterion."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean,median

from core_depth_report import read


def report(raw, questions, panel):
    rows = read(raw)
    spec = json.loads(questions.read_text())
    books = json.loads(panel.read_text())
    if (rows[0]["questions_sha256"]!=hashlib.sha256(questions.read_bytes()).hexdigest()
            or rows[0]["revision"]!=spec["revision"] or rows[-1]["seconds"]>265 or books["seed"]!=89001
            or {r["name"] for r in books["books"]}!={r["name"] for r in spec["books"]}):
        raise ValueError("different run, panel or resource limit")
    backend = next(r for r in rows if r["kind"]=="backend")
    if backend["selected"]!=min((k for k,v in backend["times"].items() if v),
                                key=lambda k:median(backend["times"][k])):
        raise ValueError("dense backend differs from frozen timing rule")
    result = dict(revision=spec["revision"],seconds=rows[-1]["seconds"],reason=rows[-1]["reason"],
                  backend=backend,books={})
    for doc in (r for r in rows if r["kind"]=="document"):
        i=doc["i"]
        b=spec["books"][i]
        if (doc["name"],doc["variants"])!=(b["name"],b["variants"]):
            raise ValueError("different restored contexts")
        local=[r for r in rows if r.get("i")==i]
        source={q["id"]:q for q in b["questions"]}
        answers={(r["swap"],r["query"]):r for r in local if r["kind"]=="answer"}
        counts=[r["seconds"] for r in local if r["kind"]=="variant_complete"]
        end=next(r for r in local if r["kind"]=="document_complete")
        if len(counts)==1 and counts[0]>68 and end["reason"]!="first variant time":
            raise ValueError("first variant stop did not fire")
        item=dict(variants_s=counts,checks=[r for r in local if r["kind"] in ("dense_check","sequence_check")],
                  preparation=[r for r in local if r["kind"]=="material"],seconds=end["seconds"],reason=end["reason"])
        result["books"][doc["name"]]=item
        if len(counts)<2:
            continue
        if len(answers)!=16 or len(source)!=8:
            raise ValueError("incomplete paired book")
        arms={}
        for a in ("full","wide","last","previous"):
            data=[r["arms"][a] for r in answers.values()]
            successes,margins=[],{}
            for q,ref in source.items():
                pair=[answers[swap,q]["arms"][a] for swap in (0,1)]
                if (pair[0]["gold"],pair[0]["foil"])!=(ref["gold"],ref["foil"]) or (
                        pair[1]["gold"],pair[1]["foil"])!=(ref["foil"],ref["gold"]):
                    raise ValueError("query answers do not swap")
                if any(abs(v["margin"]-v["gold_logp"]+v["foil_logp"])>1e-5 for v in pair):
                    raise ValueError("different log odds")
                margins[q]=mean(v["margin"] for v in pair)
                if all(v["margin"]>0 for v in pair):
                    successes.append(q)
            arms[a]=dict(reversals=successes,free_correct=sum(v["top"]==v["gold"] for v in data),
                         mean_margin=mean(margins.values()),mean_kl=mean(v["kl"] for v in data),
                         nll=-mean(v["gold_logp"] for v in data),median_ms=median(v["seconds"] for v in data)*1000,
                         mean_ms=mean(v["seconds"] for v in data)*1000)
        sensitive=set(arms["full"]["reversals"])
        for a,v in arms.items():
            kept=sensitive&set(v["reversals"])
            v.update(kept=sorted(kept),recovers_from_wide=sorted(kept-set(arms["wide"]["reversals"])),
                     loses_from_wide=sorted((sensitive&set(arms["wide"]["reversals"]))-kept),
                     speed_to_full=arms["full"]["median_ms"]/v["median_ms"])
        item["arms"]=arms
    complete=[b["arms"] for b in result["books"].values() if "arms" in b]
    if len(complete)==2:
        full=sum(len(v["full"]["reversals"]) for v in complete)
        kept=sum(len(v["last"]["kept"]) for v in complete)
        net=kept-sum(len(v["wide"]["kept"]) for v in complete)
        result["decision"]=dict(full=full,kept=kept,net=net,eligible=(
            all(len(v["full"]["reversals"])>=3 and v["last"]["speed_to_full"]>=1.1 for v in complete)
            and net>=2 and kept>=.9*full))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","questions","panel"):
        p.add_argument(key,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
