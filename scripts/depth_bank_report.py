"""Evaluate calibrated pairs, constrained output envelopes, and the value of deepening the current token."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from logit_direction import digest, read
from matched_response_cost import optimize, qmean, quality
from source_additivity import min_cost


NATIVE = ("native5","native6","native7","native8")
CASES = ("A","B","C","D")
PAIRS = ("AB","AC","AD","BC","BD","CD")


def pruning_menu(points):
    curve = []
    for cost in sorted(set(c for c,_ in points)):
        kl = min(q for c,q in points if c==cost)
        if not curve or kl<curve[-1][1]:
            curve.append((cost,kl))
    return curve


def aligned_bound(reference, prices):
    data = read(reference)
    if data[-1].get("positions")!=3584:
        raise ValueError("incomplete aligned-history controls")
    output = {}
    for corpus in ("wiki_test","pg19"):
        scores = {name:np.concatenate([r["kl"] for r in data if r.get("corpus")==corpus and r.get("arm")==name])
                  for name in (*NATIVE,"ideal_past")}
        gain = np.sort(scores["ideal_past"]-scores["native7"])[::-1]
        n = len(gain)
        loss = scores["ideal_past"].mean()-np.r_[0.,np.cumsum(gain)]/n
        native = [(prices[m]/1e9,float(scores[m].mean())) for m in NATIVE]
        def solve(menu):
            x = list(range(n+1))
            for k in range(n):
                for _,q in menu:
                    if min(loss[k:k+2])<q<max(loss[k:k+2]):
                        x.append(k+(q-loss[k])/(loss[k+1]-loss[k]))
            def entry(b):
                q = float(np.interp(b,np.arange(n+1),loss))
                c = (prices["native5"]+(prices["native7"]-prices["native5"])*b/n)/1e9
                return dict(selected=b,fraction=b/n,kl=q,GB=c,matched_KL_ratio=min_cost(q,menu)/c)
            return max((entry(b) for b in x),key=lambda p:p["matched_KL_ratio"])
        better = pruning_menu([*native,(prices["native5"]/1e9,float(scores["ideal_past"].mean()))])
        output[corpus] = dict(positions=n,native=solve(native),including_fixed_deep_history=solve(better))
    return output


def report(root,protocol):
    raw,old,budget,completion,ref = [root/x for x in ("154/readouts.jsonl","152/sources.jsonl","152/summary.json",
                                                       "153/summary.json","151/outcomes.jsonl")]
    data,pr,source = read(raw),read(old),read(ref)
    prices = json.loads(budget.read_text())["native_matrix_bytes"].copy()
    schedules = json.loads(completion.read_text())
    if (data[0]["protocol_sha256"]!=digest(protocol) or data[0]["previous_sha256"]!=digest(old)
            or schedules["previous_sha256"]!=digest(old) or data[-1].get("positions")!=512 or data[1].get("positions")!=256):
        raise ValueError("incomplete or mismatched comparison")
    docs = {(r["corpus"],r["i"]):r for r in data if r["kind"]=="document"}
    past = {(r["corpus"],r["i"]):r for r in pr if r["kind"]=="document"}
    ref_151 = {(r["corpus"],r["i"]):r for r in source if r.get("arm")=="ideal_past"}
    if set(docs)!=set(past) or len(docs)!=8:
        raise ValueError("held-out set differs")
    tables = {(r["corpus"],r["i"],r["arm"]):r for r in data if r["kind"]=="arm"}
    tables.update({(r["corpus"],r["i"],r["arm"]):r for r in pr if r.get("arm") in NATIVE})
    names = sorted({k[2] for k in tables})
    singles = [*CASES,*("scaled_"+n for n in CASES)]
    sched = ("prefix_period2","prefix_period4","prefix_period8","prefix_online4",
             "sync_period2","sync_period4","sync_period8","sync_online4")
    prices.update({n:prices["native5"] for n in names if n not in NATIVE})
    prices.update({n:schedules["matrix_bytes"][n] for n in sched})
    full,domains = {n:[] for n in (*names,*sched)},{}
    for corpus in ("wiki_test","pg19"):
        keys = sorted(k for k in docs if k[0]==corpus)
        scores = {}
        for n in names:
            rows = [quality(tables,k,n,tables[(*k,"native8")]["chosen"]) for k in keys]
            q = [qmean(x) for x in zip(*rows,strict=True)]
            full[n].extend(q)
            scores[n] = dict(kl=float(q[0]),nll=float(q[1]),teacher_matches=int(256*(1-q[2])))
        for n in sched:
            m = schedules["corpora"][corpus]["scores"][n]
            full[n].extend([Q(m["kl"]),Q(m["nll"]),1-Q(m["teacher_matches"],256)])
            scores[n] = m
        lower_all,upper_all,identities = [],[],[]
        mean_abs_d,exact_d,fp64_err = [],0,[]
        for key in keys:
            doc = docs[key]
            if doc["prefix_token_sha256"]!=past[key]["prefix_token_sha256"] or doc["labels"]!=past[key]["labels"]:
                raise ValueError("text differs")
            pair_rows = {r["pair"]:r for r in data if (r.get("corpus"),r.get("i"))==key and r["kind"]=="interval"}
            if set(pair_rows)!=set(PAIRS):
                raise ValueError("missing permitted logit pair")
            lower,upper = (np.array([pair_rows[p][f] for p in PAIRS]) for f in ("lower","upper"))
            joint = tables[(*key,"oracle_pair")]
            if (np.max(np.abs(lower.min(0)-doc["lower"]))>1e-7
                    or np.max(np.abs(upper.min(0)-joint["kl"]))>2e-6 or np.any(upper+1e-7<lower)
                    or not np.array_equal(upper.argmin(0),doc["best_ids"])):
                raise ValueError("inconsistent best-of-six endpoint")
            lower_all.extend(lower.min(0))
            upper_all.extend(upper.min(0))
            identities.extend(doc["best_ids"])
            old_d = ref_151[key]
            new_d = tables[(*key,"D")]
            mean_abs_d.extend(abs(a-b) for a,b in zip(new_d["kl"],old_d["kl"][:64],strict=True))
            exact_d += sum(a==b for a,b in zip(new_d["chosen"],old_d["chosen"][:64],strict=True))
            for r in doc["fp64_checks"]:
                fp64_err.append(max(abs(a-b) for a,b in zip(r["fp64_interval"],r["fp32_interval"],strict=True)))
        best_lower = float(np.mean(lower_all))
        best_upper = float(np.mean(upper_all))
        # These are measured inequalities in floating point. Price a slightly more optimistic oracle.
        numeric_slack = max(2e-6,2*max(fp64_err))
        oracle_limits = {}
        for tag,menu in (("native",NATIVE),("native_singles_sync",(*NATIVE,*singles,*sched))):
            feasible = pruning_menu([(prices[n]/1e9,scores[n]["kl"]) for n in menu])
            cost = min_cost(max(0.,best_lower-numeric_slack),feasible)
            oracle_limits[tag] = cost/(prices["native5"]/1e9)
        stream = {}
        for r in data:
            if r.get("corpus")==corpus and r["kind"]=="stream":
                n = len(r["kl"])
                calc = tables[(corpus,r["i"],r["arm"])]
                diff = np.array(r["kl"])-calc["kl"][:n]
                stream[r["arm"]] = dict(positions=n,same_choice=sum(a==b for a,b in zip(r["chosen"],calc["chosen"])),
                                         mean_abs_kl=float(np.abs(diff).mean()),max_abs_kl=float(np.abs(diff).max()))
        canonical, = [r for r in data if r["kind"]=="canonical" and r["corpus"]==corpus]
        observations = [r for k in keys for r in docs[k]["attention_audits"]]
        domains[corpus] = dict(scores=scores,best_pair_mean_interval=[best_lower,best_upper],
            largest_per_position_bracket=float(np.max(np.asarray(upper_all)-lower_all)),
            best_pair_counts=dict(zip(PAIRS,map(int,np.bincount(identities,minlength=6)))), fp64_max_kl_difference=max(fp64_err),
            slack_in_priced_oracle=numeric_slack,oracle_KL_matrix_ratios=oracle_limits,
            earlier_midpoint_control=dict(identical_choices=exact_d,max_abs_kl=max(mean_abs_d)),
            max_attention_change_error=max(r["delta"] for r in observations),
            max_attention_output_error=max(r["output"] for r in observations),
            same_first_logit=max(docs[k]["first_token_max_logit"] for k in keys),stream=stream,
            canonical=dict(positions=len(canonical["previous_kl"]), KL_mean=float(np.mean(canonical["previous_kl"])),
                KL_max=max(canonical["previous_kl"]), same_choice=sum(a==b for a,b in zip(canonical["previous_chosen"],canonical["native_chosen"]))))
    learned = data[1]
    candidates = ["fit_"+learned["pair"],"scaled_"+learned["single"],"oracle_pair"]
    common = {}
    for n in candidates:
        common[n]={}
        for tag,menu in (("native",NATIVE),("native_singles_sync",(*NATIVE,*singles,*sched))):
            out = optimize(full,prices,menu,n)
            common[n][tag] = dict(**out,matched_matrix_ratio=out["mean_GB"]*1e9/prices[n])
    return dict(revision=data[0]["revision"],input_sha256={f.name:digest(f) for f in (raw,old,budget,completion,ref,protocol)},
                fit=learned,seconds=data[-1]["seconds"],corpora=domains,common_quality=common,
                earlier_aligned_selectivity=aligned_bound(ref,prices))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("protocol",type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
