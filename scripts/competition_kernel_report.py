"""Audit signed corrections against the same per-token reference, and enumerate their cost."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

from candidate_margins_report import arm_summary, interval, read


def report(raw,reference,weights):
    rows = read(raw)
    prev = read(reference)
    setup = rows[0]
    if rows[-1]["kind"]!="complete" or setup["reference_sha256"]!=hashlib.sha256(reference.read_bytes()).hexdigest():
        raise ValueError("incomplete run or different E114 panel")
    fitted = next(r for r in rows if r["kind"]=="fit")
    saved = next(r for r in rows if r["kind"]=="weights")
    if (saved["sha256"]!=hashlib.sha256(weights.read_bytes()).hexdigest() or
            any(v["normal_relative_residual"]>=.002 for v in fitted["methods"].values())):
        raise ValueError("fit failed checks")
    previous = {(r["corpus"],r["i"],r["arm"]):r for r in prev if r["kind"]=="arm"}
    docs = {(r["corpus"],r["i"]):r for r in prev if r["kind"]=="document"}
    margins = {(r["corpus"],r["i"]):r["margin"] for r in prev if r["kind"]=="geometry" and r["source"]=="q4"}
    controls = {k:[] for k in ("wiki_test","pg19")}
    armnames = {k+s for k in ("static_linear","static_rbf","linear","rbf") for s in ("_8","_full")}
    all_arms = {(r["corpus"],r["i"],r["arm"]):r for r in rows if r["kind"]=="arm"}
    for entry in (r for r in rows if r["kind"]=="document"):
        k = entry["corpus"],entry["i"]
        if (not entry["native_checked"] or docs[k]["token_sha256"]!=entry["token_sha256"] or
                docs[k]["seed"]!=entry["seed"]):
            raise ValueError("unpaired sample")
        controls[k[0]].append(k)
    if set(controls["wiki_test"]+controls["pg19"])!=set(docs) or len(all_arms)!=len(docs)*len(armnames):
        raise ValueError("missing panel")
    results = {}
    for corpus,keys in controls.items():
        base = [x for key in keys for x in previous[*key,"q4"]["chosen"]]
        target = [x for key in keys for x in previous[*key,"bf8"]["chosen"]]
        scores = {}
        for a in sorted(armnames|{"q4","q5","fp32_read8","margin_full"}):
            source = all_arms if a in armnames else previous
            batch = [source[*key,a] for key in keys]
            for key,r in zip(keys,batch,strict=True):
                truth = previous[*key,"bf8"]["chosen"]
                if not isclose(r["top1"],mean(x==t for x,t in zip(r["chosen"],truth,strict=True)),abs_tol=1e-6):
                    raise ValueError("inconsistent top1")
            scores[a] = arm_summary(batch,base,target)
        primary,lin,q4,q5 = (scores[k] for k in ("rbf_8","linear_8","q4","q5"))
        oracle = round(q4["top1"]*len(target))+primary["corrected"]
        gap = [v for key in keys for v in margins[key]]
        strata = {}
        for label,positions in (("to_half",[j for j,v in enumerate(gap) if v<=.5]),
                                ("half_to_two",[j for j,v in enumerate(gap) if .5<v<=2]),
                                ("above_two",[j for j,v in enumerate(gap) if v>2])):
            changes = {}
            for arm in ("q5","bf4","margin_full","rbf_8"):
                source = all_arms if arm in armnames else previous
                chosen = [x for key in keys for x in source[*key,arm]["chosen"]]
                delta = [int(chosen[j]==target[j])-int(base[j]==target[j]) for j in positions]
                changes[arm]=dict(corrected=delta.count(1),broken=delta.count(-1),net=sum(delta))
            strata[label]=dict(n=len(positions),changes=changes)
        results[corpus] = dict(scores=scores,positions=len(target),max_hits_switch_q4_rbf=oracle,
            max_agreement_switch_q4_rbf=oracle/len(target),q4_gap_strata=strata,
            rbf_over_linear_doc_interval=interval([all_arms[*k,"rbf_8"]["top1"]-all_arms[*k,"linear_8"]["top1"] for k in keys]),
            rbf_over_q4_doc_interval=interval([all_arms[*k,"rbf_8"]["top1"]-previous[*k,"q4"]["top1"] for k in keys]),
            gate=(primary["top1"]>=max(q4["top1"]+.03,q5["top1"],lin["top1"]+.02) and primary["nll"]<=q5["nll"]+.05))
    m,k,d,v = setup["width"],setup["k"],fitted["width"],fitted["vocab"]
    # Inference can gather the eight precomputed token features and the eight BF16 output rows.
    # Activation reads, normalization, exponents and the existing shortlist selection are additional.
    cost = dict(context_dot_macs=m*d,mix_macs=(m+1)*m,candidate_kernel_macs=k*m,
                fine_rescore_macs=k*d,estimated_shortlist_total_macs=m*d+(m+1)*m+k*m+k*d,
                vocabulary_kernel_macs=v*m,fp32_table_bytes=v*m*4,
                fp32_context_centers_bytes=m*d*4,fp32_coeff_bytes=(m+1)*m*4,
                fp32_context_stats_bytes=2*m*4,selected_fp32_table_read_bytes=k*m*4,
                selected_bf16_head_rows_bytes=k*d*2)
    return dict(setup=setup,fit=fitted,learned=saved,corpora=results,cost=cost,complete=rows[-1],
                proceed=all(s["gate"] for s in results.values()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","reference","weights"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.raw,a.reference,a.weights),indent=2))
