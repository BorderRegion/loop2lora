"""Audit same-state terminal reader comparisons against the original paired controls."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(raw, reference):
    rows, ref = read(raw), read(reference)
    if (rows[0]["revision"]!=ref[0]["revision"] or rows[0]["variants"]!=ref[0]["variants"]
            or rows[-1]["seconds"]>95):
        raise ValueError("different task or resource limit")
    original = {(r["arm"],r["swap"]):r["responses"] for r in ref if r["kind"]=="answer"}
    queries = ref[0]["queries"]
    dense = [q for q in queries if all(original["dense",s][q]["margin"]>0 for s in (0,1))]
    local = {(r["swap"],r["query"]):r for r in rows if r["kind"]=="answer"}
    counts = [r["seconds"] for r in rows if r["kind"]=="variant_complete"]
    if len(counts) not in (1,2) or (len(counts)==1)!=(counts[0]>47) or len(local)!=len(counts)*len(queries):
        raise ValueError("incomplete or unauthorized comparisons")
    result=dict(revision=ref[0]["revision"],seconds=rows[-1]["seconds"],variants_s=counts,
                dense_reference_successes=dense,hit_by_question={})
    policies = rows[0]["policies"]
    for (swap,q), r in local.items():
        if set(r["responses"])!=set(policies) or (r["source"]//8-2 < 2 or r["alternative"]==r["source"]):
            raise ValueError("different actions or source blocks")
        base, old = r["responses"]["wide"], original["native",swap][q]
        if (base["top"]!=old["top"] or max(abs(base[k]-old[k]) for k in ("gold_logp","foil_logp","margin"))>.02
                or any((v["gold"],v["foil"])!=(old["gold"],old["foil"]) or
                       abs(v["margin"]-v["gold_logp"]+v["foil_logp"])>1e-5 for v in r["responses"].values())):
            raise ValueError("wrong labels or changed ordinary wide control")
        hits = r["reference_hit_by_layer_head"]
        if len(hits)!=24 or any(len(h)!=16 or not set(h)<={0,1} for h in hits):
            raise ValueError("incomplete head or layer hits")
        result["hit_by_question"][str(swap)+"/"+q]=sum(sum(h) for h in hits)/384
    if len(counts)==2:
        outcomes = {}
        for a in policies:
            metrics = {}
            for q in queries:
                pair = [local[s,q]["responses"][a] for s in (0,1)]
                metrics[q]=dict(margins=[v["margin"] for v in pair],reverses=all(v["margin"]>0 for v in pair),
                                free_correct=sum(v["gold"]==v["top"] for v in pair))
            outcomes[a] = dict(queries=metrics, reversals=sum(v["reverses"] for v in metrics.values()),
                               mean_margin=mean(m for v in metrics.values() for m in v["margins"]),
                               free_correct=sum(v["free_correct"] for v in metrics.values()),
                               restores_dense_pairs=all(metrics[q]["reverses"] for q in dense))
        result["arms"]=outcomes
        q="0-1-0"
        for a in ("source","late"):
            diff=outcomes[a]["queries"][q]["margins"][1]-outcomes["foil"]["queries"][q]["margins"][1]
            outcomes[a].update(swapped_failed_margin_vs_foil=diff,qualifies=outcomes[a]["restores_dense_pairs"] and diff>=1)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("reference",type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
