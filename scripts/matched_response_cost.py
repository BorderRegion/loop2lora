"""Certify a common baseline policy at each achieved quality on both corpora."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from logit_direction import digest, read

CORPORA = ("wiki_test", "pg19")
FIELDS = ("kl", "nll", "teacher_disagreement")
NATIVE = ("native4", "native5", "native6", "native8")
TARGETS = ("dense4", "gates128", "sub_layers", "full_ffn", "priv_ffn")
ONE_GB = 10**9


def qmean(values):
    return sum(map(Q, values), Q(0)) / len(values)


def quality(rows, key, name, teacher):
    r = rows[(*key, name)]
    if any(len(r[f]) != len(teacher) for f in ("kl", "nll", "chosen")):
        raise ValueError("different number of positions")
    return (qmean(r["kl"]), qmean(r["nll"]), Q(sum(a!=b for a,b in zip(r["chosen"],teacher)),len(teacher)))


def optimize(data, prices, names, target):
    # Using excess losses makes the dual bound independent of any large absolute loss.
    delta = [[x-y for x,y in zip(data[n], data[target], strict=True)] for n in names]
    cost = [Q(prices[n],ONE_GB) for n in names]
    res = linprog(np.array(cost,dtype=float), A_ub=np.array(delta,dtype=float).T, b_ub=np.zeros(len(data[target])),
                  A_eq=np.ones((1,len(names))), b_eq=[1], bounds=(0,1), method="highs")
    if not res.success:
        raise ValueError(res.message)
    # Round onto a fixed simplex. The native-eight endpoint improves every loss here.
    grid = 10**9
    counts = [int(max(0.,x)*grid) for x in res.x]
    deep = names.index("native8")
    counts[deep] += grid - sum(counts)
    if not all(x < 0 for x in delta[deep]):
        raise ValueError("deep repair policy is not strictly better on all constraints")
    def excess():
        return [sum(Q(k,grid)*d[j] for k,d in zip(counts,delta)) for j in range(len(data[target]))]
    for _ in range(30):
        if max(excess()) <= 0:
            break
        active = max((i for i in range(len(names)) if i!=deep), key=lambda i:counts[i])
        counts[active] -= 1
        counts[deep] += 1
    if min(counts)<0 or sum(counts)!=grid or max(excess())>0:
        raise ValueError("exact feasible policy could not be recovered")
    multipliers = [max(Q(0),Q(-float(x))) for x in res.ineqlin.marginals]
    lower = min(c + sum(a*b for a,b in zip(multipliers,d)) for c,d in zip(cost,delta))
    upper = sum(Q(k,grid)*c for k,c in zip(counts,cost))
    if not 0 <= upper-lower < Q(1,10**6):
        raise ValueError("exact dual bound and feasible policy disagree")
    return dict(mean_GB=float(upper), fractions_of_a_billion=dict(zip(names,counts)),
                exact_upper_GB=str(upper), exact_lower_GB=str(lower),
                dual_multipliers=[str(v) for v in multipliers], gap_GB=float(upper-lower),
                excess_losses=list(map(float,excess())))


def report(root):
    files = ("142/secants.jsonl", "143/transport.jsonl", "143/summary.json", "142/summary.json",
             "025/text.jsonl", "022/shortlist.jsonl", "024/lora.pt", "131/bounds.json")
    hashes = {name:digest(root/name) for name in files}
    a,b,merged,early = [read(root/f) for f in (files[0],files[1],files[4],files[5])]
    book = json.loads((root/files[7]).read_text())
    s143, s142 = (json.loads((root/files[k]).read_text()) for k in (2,3))
    if (len({a[0]["revision"],b[0]["revision"],early[0]["model_revision"]})!=1
            or b[0]["reference_sha256"]!=hashes[files[0]] or merged[0]["reference"]!=early[0]
            or merged[0]["checkpoint_sha256"]!=hashes["024/lora.pt"] or
            any(row[-1]["kind"]!="complete" for row in (a,b,merged,early))
            or s143["sha256"]["transport.jsonl"]!=hashes[files[1]] or s142["sha256"]["secants.jsonl"]!=hashes[files[0]]):
        raise ValueError("model, prices or held-out inputs disagree")
    docs = {(r["corpus"],r["i"]):r for r in a if r["kind"]=="document"}
    doc_b = {(r["corpus"],r["i"]):r for r in b if r["kind"]=="document"}
    prior_docs = {(r["corpus"],r["i"]):r for r in early if r["kind"]=="document"}
    if not set(docs)==set(doc_b)==set(prior_docs) or len(docs)!=24:
        raise ValueError("document set differs")
    for key,r in docs.items():
        if (r["token_sha256"]!=doc_b[key]["token_sha256"] or r["meta"]!=prior_docs[key]["metadata"]
                or r["seed"]!=prior_docs[key]["seed"] or len(r["labels"])!=prior_docs[key]["length"]):
            raise ValueError("baseline read different inputs")
    tables = [{(r["corpus"],r["i"],r["arm"]):r for r in rows if r["kind"]=="arm"} for rows in (a,b)]
    lora = {(r["corpus"],r["i"],r["arm"]):r for r in merged if r["kind"]=="article"}
    names = (*NATIVE,"merged4",*TARGETS)
    data = {n:[] for n in names}
    for corpus in CORPORA:
        keys = sorted(k for k in docs if k[0]==corpus)
        for n in names:
            values = []
            for k in keys:
                teacher = tables[0][(*k,"native8")]["chosen"]
                if n in (*NATIVE,"merged4"):
                    row = lora[(*k,n)]
                    baseline = [Q(row["kl"]), Q(row["nll"]), 1-Q(round(row["top1"]*len(teacher)),len(teacher))]
                    if n in NATIVE:
                        obs = quality(tables[1],k,n,teacher)
                        if max(abs(x-y) for x,y in zip(obs,baseline)) > .000002:
                            raise ValueError("merged-weight comparison uses different native scores")
                        baseline = obs
                    values.append(baseline)
                else:
                    table = tables[0] if n in ("sub_layers","priv_ffn") else tables[1]
                    values.append(quality(table,k,n,teacher))
            data[n].extend(qmean(column) for column in zip(*values))
    prices = book["cost_bytes"]
    c5, c6 = prices["native5"], prices["native6"]
    base = c5 + s142["bytes"]["adapter_B"]
    ff = 4 * 3 * 5280 * 17920 * 2
    extra = {n:s143["matrix_cost"][n]["added_matrix_bytes"] for n in ("dense4","gates")}
    candidates = dict(dense4=base+extra["dense4"],gates128=base+extra["gates"],sub_layers=base,full_ffn=base+ff,priv_ffn=base)
    results = {}
    for n in TARGETS:
        needs = [(five-goal)/(five-six) for five,six,goal in zip(data["native5"],data["native6"],data[n],strict=True)]
        w = max(Q(0),max(needs))
        if w>1 or any((1-w)*a+w*b>t for a,b,t in zip(data["native5"],data["native6"],data[n],strict=True)):
            raise ValueError("simple native mixture fails an exact quality condition")
        comparison = {k:optimize(data,prices,menu,n) for k,menu in
                      (("native",NATIVE),("native_or_merged",(*NATIVE,"merged4")))}
        best = Q(comparison["native_or_merged"]["exact_upper_GB"])*ONE_GB
        cost = candidates[n]
        results[n] = dict(candidate_matrix_bytes=cost,native6_fraction_per_metric=list(map(float,needs)),
                          common_5_6_fraction=float(w),common_5_6_fraction_exact=str(w),
                          common_5_6_cost_GB=float((c5+w*(c6-c5))/ONE_GB),baselines=comparison,
                          matched_byte_ratio=float(best/cost),free_correction_and_adapter_ratio=float(best/c5),
                          free_correction_with_adapter_ratio=float(best/base),
                          max_additional_bytes_over_five_for_1_15=float(best*20/23-c5),
                          simple_policy_required_native6_fraction_for_1_15=float((Q(23,20)*cost-c5)/(c6-c5)))
    return dict(revision=a[0]["revision"],wiki_revision=a[0]["wiki_revision"],quality_order=[f"{c}/{m}" for c in CORPORA for m in FIELDS],
                quality={n:list(map(float,values)) for n,values in data.items()},bounds=results,
                native5_bytes=c5,native6_bytes=c6,ffn_matrix_bytes=ff,inputs_sha256=hashes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    print(json.dumps(report(p.parse_args().evidence),indent=2,allow_nan=False))
