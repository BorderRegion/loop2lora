"""Audit the cost of writing the forecast and its effect relative to actual deeper values."""

import argparse
import json
from pathlib import Path
from statistics import mean

from causal_value_source_report import bootstrap, index
from distributed_refresh_report import native_mixture
from logit_direction import digest, read


def report(args):
    rows, prev = read(args.raw), read(args.previous)
    bound = json.loads(args.bound.read_text())
    if (rows[-1]["kind"] != "complete" or prev[-1]["kind"] != "complete" or
            rows[0]["previous_sha256"] != digest(args.previous)):
        raise ValueError("different E132 source")
    documents, old_docs = index(rows,"document"), index(prev,"document")
    arms, old = index(rows,"arm","arm"), index(prev,"arm","arm")
    writes = index(rows,"write")
    names = ["native4","native5","native6","native8","same_cap","same_true_v","same_pred_rank",
             "shift_cap","shift_true_v","shift_true_kv","shift_true_rank","shift_pred_rank","shift_plain_rank",
             "shift_full_replay","shift_slope"]
    if (documents.keys() != old_docs.keys() or documents.keys() != writes.keys() or len(arms)!=len(names)*len(documents)):
        raise ValueError("different windows or methods")
    for key,doc in documents.items():
        if any(doc[f]!=old_docs[key][f] for f in ("seed","labels","token_sha256","pair")):
            raise ValueError("different historical sources")
        for n in names[:4]:
            a,b=arms[key+(n,)],old[key+(n,)]
            if any(a[f]!=b[f] for f in ("chosen","margin")) or any(
                    abs(x-y)>1e-5 for f in ("kl","nll") for x,y in zip(a[f],b[f],strict=True)):
                raise ValueError("native control differs")
        # No past token exists at position zero in either prefix schedule.
        top = [arms[key+(n,)]["chosen"][0] for n in names[4:]]
        if len(set(top))!=1:
            raise ValueError("a future source changed the first position")
    errors = [x for r in rows if r["kind"]=="check" for x in r["errors"]]
    if len(errors)!=176:
        raise ValueError("incomplete physical assembly checks")
    rank, d, head_dim, head_layers = rows[0]["rank"],5280,96,220
    extra = dict(injection=2*d*(2*d),encoder=2*head_layers*rank*d,decoder=2*head_layers*rank*head_dim,
                 correction_cache_per_token=2*rank*head_layers)
    price = sum(extra[k] for k in ("injection","encoder","decoder"))
    baseline = bound["cost_bytes"]
    next_core = baseline["native6"]-baseline["native5"]
    if price!=187207680 or price>baseline["native6"]/1.15-baseline["native5"]:
        raise ValueError("packed forecast does not fit the proposed price")
    panels = {}
    for corpus in sorted({k[0] for k in documents}):
        keys = sorted(k for k in documents if k[0]==corpus)
        def column(arm,f):
            return [x for k in keys for x in arms[k+(arm,)][f]]
        def paired(a,b):
            return bootstrap([mean(arms[key+(a,)]["kl"])-mean(arms[key+(b,)]["kl"]) for key in keys])
        targets=column("native8","chosen")
        shallow=column("native4","chosen")
        close=[v<=.5 for v in column("native4","margin")]
        labels=[v for k in keys for v in documents[k]["labels"]]
        n=len(labels)
        stats={}
        for name in names:
            chosen=column(name,"chosen")
            success=[i==t for i,t in zip(chosen,targets,strict=True)]
            stats[name]=dict(kl=mean(column(name,"kl")),nll=mean(column(name,"nll")),teacher_top=sum(success),
                             teacher_top_rate=mean(success),text_top=sum(i==t for i,t in zip(chosen,labels,strict=True)),
                             close_corrected=sum(c and a!=t and b for c,a,t,b in zip(close,shallow,targets,success,strict=True)),
                             close_lost=sum(c and a==t and not b for c,a,t,b in zip(close,shallow,targets,success,strict=True)))
        kl=lambda name:stats[name]["kl"]
        greedydiff=mean(a!=b for a,b in zip(column("native5","chosen"),column("same_cap","chosen"),strict=True))
        numeric_kl=abs(kl("native5")-kl("same_cap"))
        if numeric_kl>.004 or greedydiff>.04:
            raise ValueError("explicit attention disagrees with native five")
        metrics={}
        for base in ("same","shift"):
            start=kl(base+"_cap")
            full_gain=start-kl(base+"_true_v")
            options=[name for name in names if name.startswith(base+"_")]
            for name in options:
                s=stats[name]
                metrics[name]=dict(KL_gain_vs_same_reader=start-s["kl"],fraction_of_true_V_gain=(
                    (start-s["kl"])/full_gain if abs(full_gain)>1e-9 else None),
                    KL_excess_vs_six=s["kl"]-kl("native6"),NLL_excess_vs_six=s["nll"]-stats["native6"]["nll"],
                    top_difference_vs_six=s["teacher_top_rate"]-stats["native6"]["teacher_top_rate"])
                if name.endswith(("pred_rank","plain_rank")):
                    mix=native_mixture(stats,s["kl"])
                    metrics[name]["equivalent_ratio"]=(baseline["native4"]+(mix["mean_depth"]-4)*next_core)/(baseline["native5"]+price)
        energy={}
        for label in ("output","plain"):
            by_layer=[]
            for i in range(4):
                group=[m["energy"] for key in keys for m in writes[key]["measurements"] if m["layer"]==i and m["basis"]==label]
                if len(group)!=len(keys):
                    raise ValueError("missing projected value")
                true,err,slope,numeric,exact,full,full_error=map(sum,zip(*group,strict=True))
                by_layer.append(dict(predicted_R2_zero_origin=1-err/true,old_motion_R2_zero_origin=1-slope/true,
                                     encoded_vs_full_replay_relative_squared_error=numeric/exact,
                                     uncompressed_replay_R2_zero_origin=1-full_error/full))
            if by_layer[0]["predicted_R2_zero_origin"]<.997:
                raise ValueError("the exact next input at the first layer was lost")
            energy[label]=by_layer
        panels[corpus]=dict(n=n,stats=stats,metrics=metrics,first_layer_and_later=energy,
            paired_KL=dict(actual_V=paired("shift_cap","shift_true_v"),predicted_V=paired("shift_cap","shift_pred_rank"),
                           output_vs_plain=paired("shift_plain_rank","shift_pred_rank"),predicted_vs_oracle=paired("shift_pred_rank","shift_true_rank")),
            reference_greedy_disagreement=greedydiff,reference_KL_difference=numeric_kl)
    if sum(v["n"] for v in panels.values())!=rows[-1]["positions"]:
        raise ValueError("incomplete positions")
    return dict(panels=panels,additional_matrix_bytes=price,write_and_read=extra,
                eligible_extra_bytes=baseline["native6"]/1.15-baseline["native5"],max_fixed_six_ratio=baseline["native6"]/(baseline["native5"]+price),
                physical_checks=len(errors),max_physical_error=max(errors),raw_seconds=rows[-1]["seconds"],
                factor_seconds=rows[0]["factor_s"],inputs_sha256={str(p):digest(p) for p in (args.raw,args.previous,args.bound)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","previous","bound"):
        p.add_argument(n,type=Path)
    print(json.dumps(report(p.parse_args()),indent=2,allow_nan=False))
