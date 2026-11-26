"""Audit the two held-out corpora and quantify rank flips, margins and learned corrections."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
import random
from statistics import mean, median


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def interval(deltas):
    rng = random.Random(114027)
    draws = sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(2000))
    return [draws[49],draws[1950]]


def arm_summary(rows,baseline,target):
    choices = [i for row in rows for i in row["chosen"]]
    corrected = sum(a!=t and b==t for a,b,t in zip(baseline,choices,target,strict=True))
    broken = sum(a==t and b!=t for a,b,t in zip(baseline,choices,target,strict=True))
    return dict(top1=mean(i==t for i,t in zip(choices,target,strict=True)),
                nll=mean(r["nll"] for r in rows),kl=mean(r["kl"] for r in rows),
                corrected=corrected,broken=broken)


def grouped(source,rank,gap):
    levels = (("tied",None,0),("to_0.5",0,.5),("to_1",.5,1.),("to_2",1.,2.),("above_2",2.,None))
    strata = {}
    for name,lower,upper in levels:
        ix = [j for j,g in enumerate(gap) if (lower is None or g>lower) and (upper is None or g<=upper)]
        strata[name] = dict(n=len(ix),flipped=sum(rank[j]>1 for j in ix))
    if sum(r["n"] for r in strata.values())!=len(rank):
        raise ValueError(f"incorrect gap strata for {source}")
    return dict(coverage={k:mean(r<=k for r in rank) for k in (1,2,4,8,32)},
                margin_mean=mean(gap),margin_median=median(gap),strata=strata)


def summarize(raw,old,checkpoint):
    rows = read(raw)
    setup = rows[0]
    if rows[-1]["kind"]!="complete" or setup["eval_reference_sha256"]!=hashlib.sha256(old.read_bytes()).hexdigest():
        raise ValueError("different reference or incomplete panel")
    fit = [r for r in rows if r["kind"]=="fit"]
    learned = next(r for r in rows if r["kind"]=="heads")
    if learned["sha256"]!=hashlib.sha256(checkpoint.read_bytes()).hexdigest() or len(fit)!=4:
        raise ValueError("incomplete fit or different saved weights")
    previous = read(old)
    ref = {(r["corpus"],r["i"]):r for r in previous if r["kind"]=="document"}
    base = {(r["corpus"],r["i"],r["arm"]):r for r in previous if r["kind"]=="article"}
    required = {"bf4","bf5","bf6","bf8","q4","q5","q8","fp32_read8","contrast8",
                *[method+"_"+mode for method in ("hidden","distill","margin") for mode in ("8","full")]}
    result = {}
    for corpus,documents in (("wiki_test",16),("pg19",8)):
        selected = [r for r in rows if r.get("corpus")==corpus]
        docs = {r["i"]:r for r in selected if r["kind"]=="document"}
        arms = {(r["i"],r["arm"]):r for r in selected if r["kind"]=="arm"}
        geometry = {(r["i"],r["source"]):r for r in selected if r["kind"]=="geometry"}
        pair = {r["i"]:r for r in selected if r["kind"]=="pair"}
        if set(docs)!=set(range(documents)) or len(arms)!=documents*len(required):
            raise ValueError("missing comparisons")
        for i,doc in docs.items():
            n = len(doc["labels"])
            if (doc["seed"],doc["meta"],n)!=(ref[corpus,i]["seed"],ref[corpus,i]["metadata"],ref[corpus,i]["length"]):
                raise ValueError("different text window")
            for arm in required:
                r = arms[i,arm]
                truth = arms[i,"bf8"]["chosen"]
                if len(r["chosen"])!=n or not isclose(mean(a==b for a,b in zip(r["chosen"],truth,strict=True)),r["top1"],abs_tol=1e-6):
                    raise ValueError("wrong number of choices or teacher agreement")
                if arm.startswith("bf"):
                    native = base[corpus,i,"native"+arm[2:]]
                    if any(abs(r[k]-native[k])>1e-5 for k in ("nll","kl","top1")):
                        raise ValueError("ordinary control drift")
            if pair[i]["a"]!=arms[i,"q4"]["chosen"] or any(x<0 for x in pair[i]["q4"]):
                raise ValueError("wrong orientation of candidate pair")
            for source in ("bf4","q4"):
                rank = geometry[i,source]["rank"]
                if len(rank)!=n or any((pos==1)!=(b==t) for pos,b,t in zip(rank,arms[i,source]["chosen"],truth,strict=True)):
                    raise ValueError("full-vocabulary rank disagrees with argmax")
        def flatten(table,key):
            return [x for row in table for x in row[key]]
        def choices(name):
            return flatten((arms[i,name] for i in range(documents)),"chosen")
        native,shallow = choices("bf8"),choices("q4")
        scores = {a:arm_summary([arms[i,a] for i in range(documents)],shallow,native) for a in sorted(required)}
        geometry_total = {}
        margins = {}
        for name in ("bf4","q4"):
            lines = [geometry[i,name] for i in range(documents)]
            margins[name] = flatten(lines,"margin")
            geometry_total[name] = grouped(name,flatten(lines,"rank"),margins[name])
        bf4,q8 = choices("bf4"),choices("q8")
        pairs = [pair[i] for i in range(documents)]
        narrower = [u-v for u,v in zip(margins["q4"],margins["bf4"],strict=True)]
        diff = lambda a,b:[arms[i,a]["top1"]-arms[i,b]["top1"] for i in range(documents)]
        primary = scores["margin_full"]
        real5 = scores["q5"]
        base_hits = sum(a==b for a,b in zip(shallow,native,strict=True))
        oracle_switch = {
            name:dict(max_hits=base_hits+scores[name]["corrected"],
                      max_agreement=(base_hits+scores[name]["corrected"])/len(native))
            for name in ("margin_full","bf4")
        }
        agreed = primary["top1"]>=max(scores["q4"]["top1"]+.03,real5["top1"]) and primary["nll"]<=real5["nll"]+.05
        best = max(scores[k]["top1"] for k in ("distill_full","hidden_full"))
        pair8 = flatten(pairs,"bf8")
        fine = flatten(pairs,"precise")
        result[corpus] = dict(documents=documents,n=len(native),scores=scores,geometry=geometry_total,
            precision=dict(shallow_top_flip=mean(a!=b for a,b in zip(bf4,shallow,strict=True)),
                           deep_top_flip=mean(a!=b for a,b in zip(native,q8,strict=True)),
                           q4_top_gap_smaller=mean(m<0 for m in narrower),q4_top_gap_equal=mean(m==0 for m in narrower),
                           mean_gap_change=mean(narrower),
                           shallow_pair_swapped_by_fp32=sum(v<0 for v in fine),
                           deep_bf_prefers_q4_runner_up_in_pair=sum(v<0 for v in pair8)),
            oracle_switch_from_q4=oracle_switch,primary_vs_q4_article_interval=interval(diff("margin_full","q4")),
            primary_vs_q5_article_interval=interval(diff("margin_full","q5")),quality_gate=agreed,
            advantage_over_best_same_rank=primary["top1"]-best,
            same_rank_gate=primary["top1"]>=best+.02)
    return dict(setup=setup,calibration=next(r for r in rows if r["kind"]=="calibration"),
                learned=learned,corpora=result,complete=rows[-1],
                proceed=all(c["quality_gate"] and c["same_rank_gate"] for c in result.values()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw","reference","weights"):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.raw,args.reference,args.weights),indent=2))
