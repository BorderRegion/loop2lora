"""Audit per-option scores and estimate paired ARC effects stratified by the original decisions."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean, variance

from logit_direction import digest, read


def prediction(scores, lengths):
    norm=[s/n for s,n in zip(scores,lengths,strict=True)]
    return max(range(len(norm)),key=norm.__getitem__),norm


def category(r):
    if r["change_in_correct"]>0:
        return "corrected"
    if r["change_in_correct"]<0:
        return "harmed"
    if r["changed"]:
        return "changed_wrong"
    return "stable_correct" if r["four_correct"] else "stable_wrong"


def report(a):
    data,old,routes=read(a.raw),read(a.arc),read(a.routes)
    prefix=json.loads(a.cost.read_text())
    cost=json.loads(a.write.read_text())
    setup=data[0]
    if (data[-1]["kind"]!="complete" or old[-1]["kind"]!="complete" or setup["arc_sha256"]!=digest(a.arc)
            or setup["routes_sha256"]!=digest(a.routes)):
        raise ValueError("different scoring source")
    originals={r["id"]:r for r in old if r["kind"]=="question"}
    source=defaultdict(list)
    for r in routes:
        source[category(r)].append(r["id"])
    groups={n:len(ids) for n,ids in source.items()}
    selected={qid:name for name,ids in source.items() for qid in sorted(
        ids,key=lambda x:hashlib.sha256(("136/"+x).encode()).digest())[:32]}
    rows=[r for r in data if r["kind"]=="question"]
    if groups!=setup["populations"] or {r["id"]:r["stratum"] for r in rows}!=selected or len(rows)!=160:
        raise ValueError("selection or weights changed")
    total=sum(groups.values())
    arms=list(rows[0]["scores"])
    by_arm={n:defaultdict(list) for n in arms}
    margins={n:defaultdict(list) for n in arms}
    discrepancies=Counter()
    maximum=defaultdict(float)
    for r in rows:
        orig=originals[r["id"]]
        if orig["char_lengths"]!=r["char_lengths"] or orig["gold"]!=r["gold"] or set(r["scores"])!=set(arms):
            raise ValueError("different option order")
        gold=r["gold"]
        for name in arms:
            picked,norm=prediction(r["scores"][name],r["char_lengths"])
            by_arm[name][r["stratum"]].append(int(picked==gold))
            margins[name][r["stratum"]].append(norm[gold]-max(s for j,s in enumerate(norm) if j!=gold))
            if name in ("native4","native8"):
                previous,base=prediction(orig["scores"][name[6:]],r["char_lengths"])
                discrepancies[name]+=picked!=previous
                maximum[name]=max(maximum[name],max(abs(x-y) for x,y in zip(base,norm,strict=True)))
    def stratified(samples):
        sizes={s:len(v) for s,v in samples.items()}
        avg=sum(groups[s]*mean(v) for s,v in samples.items())/total
        se=sqrt(sum((groups[s]/total)**2*(1-sizes[s]/groups[s])*variance(v)/sizes[s] for s,v in samples.items()))
        return dict(estimate=avg,approximate_interval=[avg-1.96*se,avg+1.96*se])
    def paired(name,reference,bank=by_arm):
        return stratified({s:[a-b for a,b in zip(values,bank[reference][s],strict=True)]
                           for s,values in bank[name].items()})
    results={}
    for name,values in by_arm.items():
        results[name]=dict(correct={s:sum(group) for s,group in values.items()},accuracy=stratified(values),
                           against_native8=paired(name,"native8"),against_boundary8=paired(name,"boundary8"),
                           gold_margin_against_boundary8=paired(name,"boundary8",margins))
    native_gain=paired("native8","native4")["estimate"]
    recovered=paired("forecast","native4")["estimate"]/native_gain
    improvement=paired("forecast","boundary8")
    six_gap=paired("forecast","six_boundary8")
    continues=(improvement["estimate"]>=.025 and recovered>=.75 and six_gap["estimate"]>=-.01)
    profile=prefix["cases"]["last_kv_only"]
    n=prefix["rows"]
    one=prefix["flops_per_input_row"]["core"]
    stem=n["stem"]-total
    eight=profile["eight"]
    charge=cost["additional_matrix_bytes"]
    prices=dict(native4=profile["four"],native6=eight-2*one*(n["stem"]+n["branch"]),native8=eight,
                stem8=eight-4*one*n["branch"],branch8=eight-4*one*n["stem"],boundary8=eight-4*one*stem,
                six_boundary8=eight-2*one*stem,forecast=eight-4*one*stem+4*charge*stem)
    return dict(population=total,sample=len(rows),population_strata=groups,results=results,
        archived_native_changed=dict(discrepancies),archived_max_normalized_score_difference=dict(maximum),
        forecast_vs_six_prompt=six_gap,forecast_against_shallow_prompt=improvement,native_gain_recovered=recovered,
        meets_continue_condition=continues,ideal_matrix_flops_full_population=prices,
        matrix_ratio_vs_eight={name:eight/v for name,v in prices.items()},
        width32_checks=[r["first_source_errors"] for r in data if r["kind"]=="check"],
        process_seconds=data[-1]["seconds"],inputs_sha256={str(p):digest(p) for p in (a.raw,a.arc,a.routes,a.cost,a.write)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","arc","routes","cost","write"):
        p.add_argument(arg,type=Path)
    print(json.dumps(report(p.parse_args()),indent=2,allow_nan=False))
