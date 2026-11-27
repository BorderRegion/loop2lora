"""Separate terminal write/carrier effects from feasible co-scanned gate policies."""

import argparse
import json
from pathlib import Path

import numpy as np

from coda_margin_dynamics import DOMAINS, common_policy, metrics
from completion_frontier import baseline_curve
from entry_sublayer_report import frontier, price_frontier, verify_price
from logit_direction import digest, read
from source_additivity import min_cost


def run(args):
    raw,old=read(args.raw),read(args.earlier)
    parent=json.loads(args.costs.read_text())
    ref=read(args.reference)
    docs=[r for r in raw if r["kind"]=="document"]
    before=[r for r in old if r["kind"]=="document"]
    panel=[r for r in ref if r["kind"]=="document"]
    h=raw[0]
    if (raw[-1]["kind"]!="complete" or [r["index"] for r in docs]!=list(range(32))
            or h["earlier_sha256"]!=digest(args.earlier) or h["reference_sha256"]!=digest(args.reference)
            or h["protocol_sha256"]!=digest(args.protocol) or h["script_sha256"]!=digest(args.capture)
            or parent["hashes"]["raw"]!=digest(args.reference)
            or any(r["token_sha256"]!=b["token_sha256"] for r,b in zip(docs,before,strict=True))):
        raise ValueError("inconsistent capture or price reference")
    original=[f"{family}{i}" for family in ("native","late") for i in range(4,9)]+["cal5"]
    ordinary=original+["native_odds","late_odds"]
    names=list(docs[0]["metrics"])
    p=h["physical_bytes"]
    prices={n:parent["prices"][n] for n in ordinary}
    for n in names:
        if n in prices:
            continue
        extra=p["state_adapter"] if n.startswith(("carry_","recalc_","cheap_carrier")) else 0
        if n.startswith("recalc_"):
            extra+=p["down"]+p["single_factor"]*(2 if n=="recalc_full" else 1)
        prices[n]=prices["late4"]+extra
    gb={n:v/1e9 for n,v in prices.items()}
    diagnostic=[n for n in names if n.startswith(("true_carrier","cheap_carrier_true"))]
    real=[n for n in names if n not in diagnostic+["late5"]]
    stats,rates,oracles,paired,pair_data,geo={},{},{},{},{},{}
    for domain in ("train",*DOMAINS):
        rows=[r for r in docs if r["corpus"]==domain]
        ids=[r["index"] for r in rows]
        exact=np.concatenate([panel[i]["native"]["native8"]["chosen"] for i in ids])
        truth_margin=np.concatenate([before[i]["metrics"]["teacher"]["margin"] for i in ids])
        ab=np.concatenate([before[i]["pair"] for i in ids])
        def data(records,key,path):
            return {f:np.concatenate([r[key][path][f] for r in records]) for f in ("kl","nll","chosen")}
        original_values={n:data([panel[i] for i in ids],"native",n) for n in original}
        if domain!="train":
            for n in ordinary[len(original):]:
                original_values[n]={k:np.asarray(v) for k,v in parent["positions"][domain+"_"+n].items()}
        act={n:data(rows,"metrics",n) for n in names}
        baseline={n:metrics(v,exact) for n,v in original_values.items()}
        stats[domain]=baseline|{n:metrics(v,exact) for n,v in act.items()}
        curve=baseline_curve({n:m["kl"] for n,m in baseline.items()},gb)
        rates[domain]={n:min_cost(stats[domain][n]["kl"],curve)/gb[n] for n in names}
        geo[domain]={}
        for key in ("provisional_error","replay_error"):
            vals=np.concatenate([r["checks"][key] for r in rows])
            geo[domain][key+"_rms"]=float(np.sqrt(np.mean(vals*vals)))
        geo[domain]["max_adapter_error"]=max(r["checks"]["split_adapter_relative"] for r in rows)
        y=(truth_margin<0)|((truth_margin==0)&(ab[:,1]<ab[:,0]))
        pair_data[domain]={}
        for n in names:
            m=np.concatenate([r["metrics"][n]["margin"] for r in rows])
            pred=(m<0)|((m==0)&(ab[:,1]<ab[:,0]))
            pair_data[domain][n]=dict(fixed=int((pred&y).sum()),false_flips=int((pred&~y).sum()),
                                      newly_global_b=int(((act[n]["chosen"]==ab[:,1])&(exact==ab[:,1])).sum()))
        if domain=="train":
            continue
        rng=np.random.default_rng(170123)
        boot=rng.integers(0,len(rows),(4096,len(rows)))
        paired[domain]={}
        for n,control in (("carry_fixed","late4"),("carry_gate","carry_gate_sham"),("carry_value","carry_value_sham"),
                          ("recalc_gate","carry_fixed"),("recalc_value","carry_fixed"),("recalc_full","carry_fixed"),
                          ("true_carrier_fixed","carry_fixed"),("cheap_carrier_true_write","carry_fixed")):
            diff=(act[control]["kl"]-act[n]["kl"]).reshape(len(rows),-1).mean(1)
            ci=np.quantile(diff[boot].mean(1),[.025,.975])
            paired[domain][n+"_over_"+control]=[float(diff.mean()),*ci.tolist()]
        ol={n:v["kl"] for n,v in original_values.items()}
        al={n:act[n]["kl"] for n in real}
        static=price_frontier(frontier(al,gb),np.array(curve).T)
        increment=price_frontier(frontier(ol|al,gb),frontier(ol,gb))
        oracles[domain]=dict(versus_static=static,check_static=verify_price(static,al,gb),
                            versus_ordinary_oracle=increment,check_increment=verify_price(increment,ol|al,gb),
                            check_reference=verify_price(dict(candidate_GB=increment["baseline_GB"],
                                                              kl=increment["kl"]),ol,gb))
    selected=max(real,key=lambda k:rates["train"][k])
    common={n:common_policy(stats,prices,ordinary,n) for n in names}
    return dict(revision=h["revision"],wiki_revision=h["wiki_revision"],
                hashes={k:digest(getattr(args,k)) for k in ("raw","earlier","reference","costs","protocol","capture")},
                seconds=raw[-1]["seconds"],prices=prices,real=real,diagnostic=diagnostic,training_choice=selected,
                domains=stats,equal_kl_ratio=rates,common_six_metrics=common,geometry=geo,pair_changes=pair_data,
                paired_intervals=paired,oracle=oracles)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("raw","earlier","reference","costs","protocol","capture"):
        p.add_argument(f,type=Path)
    print(json.dumps(run(p.parse_args()),separators=(",",":"),allow_nan=False))
