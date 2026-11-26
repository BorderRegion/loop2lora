"""Compare paid sparse producers, their individual causal footprints, and feasible ordinary depths."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from logit_direction import digest, read
from matched_response_cost import optimize, qmean, quality
from observed_successors_report import interval


def report(path, previous, costs):
    data=read(path)
    prior=read(previous)
    if data[0]["previous_sha256"]!=digest(previous) or data[-1].get("positions")!=512:
        raise ValueError("incomplete or mismatched panel")
    docs={(r["corpus"],r["i"]):r for r in data if r["kind"]=="document"}
    orig={(r["corpus"],r["i"]):r for r in prior if r["kind"]=="document" and r["i"]<4}
    arms={(r["corpus"],r["i"],r["arm"]):r for r in data if r["kind"]=="arm"}
    names=sorted({k[2] for k in arms})
    if set(docs)!=set(orig) or len(docs)!=8 or len(arms)!=8*len(names):
        raise ValueError("doc or arm set differs")
    for key,doc in docs.items():
        if (doc["source_token_sha256"]!=orig[key]["token_sha256"] or doc["labels"]!=orig[key]["labels"][:64]
                or doc["pair"]!=orig[key]["pair"][:64]):
            raise ValueError("sequence differs")
        a=np.array(doc["single_gain"])
        if a.shape!=(64,64) or np.max(np.abs(np.tril(a,-1)))>1e-6:
            raise ValueError("single-source effect leaked to the past")
        for route, selected in doc["selected"].items():
            if len(selected)!=16 or any(t//4!=j for j,t in enumerate(selected)):
                raise ValueError("wrong route cost")
    full={n:[] for n in names}
    domains={}
    for corpus in ("wiki_test","pg19"):
        keys=sorted(k for k in docs if k[0]==corpus)
        scores={}
        for name in names:
            rows=[quality(arms,k,name,arms[(*k,"native8")]["chosen"]) for k in keys]
            vals=[qmean(col) for col in zip(*rows,strict=True)]
            full[name].extend(vals)
            scores[name]=dict(kl=float(vals[0]),nll=float(vals[1]),teacher_matches=int(256*(1-vals[2])))
        matrices=np.stack([docs[k]["single_gain"] for k in keys])
        index=np.arange(64)
        distance=index[None,:]-index[:,None]
        diag=np.diagonal(matrices,axis1=1,axis2=2)
        other=matrices.sum(2)-diag
        bands={}
        for label,mask in (("self",distance==0),("next",distance==1),
                           ("two_to_eight",(distance>=2)&(distance<=8)),("later",distance>8)):
            contributions=matrices[:,mask]
            bands[label]=dict(signed_per_source=float(contributions.sum()/256),
                              absolute_per_source=float(np.abs(contributions).sum()/256))
        routes={}
        for route in docs[keys[0]]["selected"]:
            single_sum, own, overlap = [],[],[]
            for j,k in enumerate(keys):
                chosen=docs[k]["selected"][route]
                single_sum.append(float(matrices[j,chosen].sum()/64))
                own.append(float(diag[j,chosen].sum()/64))
                overlap.append(len(set(chosen)&set(docs[k]["selected"]["hindsight_total"]))/16)
            base=scores["native5"]["kl"]
            item=dict(single_sum_gain=mean(single_sum), self_single_gain=mean(own),
                actual_joint_gain=base-scores[route]["kl"],
                gifted_extra_gain=scores[route]["kl"]-scores[route+"_teacher_rows"]["kl"],
                fraction_shared_with_hindsight_total=mean(overlap))
            if route+"_current" in scores:
                item.update(current_gain=base-scores[route+"_current"]["kl"],past_gain=base-scores[route+"_past"]["kl"])
            routes[route]=item
        best_phase=min((f"phase{i}" for i in range(4)),key=lambda n:scores[n]["kl"])
        pairs={}
        for left,right in (("combined",best_phase),("movement",best_phase),("read",best_phase),
                          ("hindsight_total","hindsight_self"),("hindsight_total",best_phase),
                          ("hindsight_total","native6"),("combined","native6")):
            diffs=[mean(arms[(*k,left)]["kl"])-mean(arms[(*k,right)]["kl"]) for k in keys]
            pairs[left+"_minus_"+right]=dict(mean=mean(diffs),doc_interval=interval(diffs))
        metrics=[a for k in keys for a in docs[k]["attention_audits"]]
        controls={name:sum(docs[k]["previous_native"][str(name)]["matches"] for k in keys)
                  for name in (4,5,6,7,8)}
        domains[corpus]=dict(positions=256,documents=4,scores=scores,bands=bands,routes=routes,
            individual_self_future_spearman=float(spearmanr(diag.flatten(),other.flatten()).statistic),
            best_periodic=best_phase,paired_kl=pairs,previous_native_matches=controls,
            previous_native_max_kl=max(v["max_kl"] for k in keys for v in docs[k]["previous_native"].values()),
            max_early_change=max(docs[k]["absent_past_max"] for k in keys),
            max_independent_source_relative=max(max(docs[k]["single_mid_relative"]) for k in keys),
            max_explicit_delta_error=max(a["delta"] for a in metrics),max_explicit_output_error=max(a["output"] for a in metrics))
    prices=json.loads(costs.read_text())["cost_bytes"].copy()
    prices["native7"]=2*prices["native6"]-prices["native5"]
    price=(prices["native5"]+prices["native6"])//2
    bounds={}
    menu=("native5","native6","native7","native8")
    for name in ("movement","read","combined","hindsight_self","hindsight_total","hindsight_total_teacher_rows"):
        opt=optimize(full,prices,menu,name)
        bounds[name]=dict(**opt,ratio_to_paid=opt["mean_GB"]*1e9/price)
    return dict(revision=data[0]["revision"],sources_sha256=digest(path),previous_sha256=digest(previous),
                prices_sha256=digest(costs),seconds=data[-1]["seconds"],paid_matrix_bytes=price,
                native_matrix_bytes={n:prices[n] for n in menu},
                target_matrix_bytes_for_15_percent=price*1.15,corpora=domains,common_depth_policies=bounds)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("path","previous","costs"):
        parser.add_argument(arg,type=Path)
    print(json.dumps(report(**vars(parser.parse_args())),indent=2,allow_nan=False))
