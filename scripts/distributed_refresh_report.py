"""Price two partial recurrent passes against fixed and independently mixed native requests."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

from logit_direction import digest, read


def native_mixture(scores, target):
    depths = (4, 5, 6, 8)
    candidates = []
    for lo in depths:
        low = scores[f"native{lo}"]
        if low["kl"] <= target:
            candidates.append((float(lo), lo, lo, 0.))
        for hi in depths:
            high = scores[f"native{hi}"]
            if hi > lo and high["kl"] <= target < low["kl"]:
                f = (low["kl"]-target)/(low["kl"]-high["kl"])
                candidates.append((lo+f*(hi-lo), lo, hi, f))
    depth, lo, hi, f = min(candidates)
    result = dict(mean_depth=depth, shallow=lo, deep=hi, deep_probability=f)
    for m in ("kl", "nll", "teacher_top_rate"):
        result[m] = (1-f)*scores[f"native{lo}"][m]+f*scores[f"native{hi}"][m]
    return result


def process(args):
    data, prior = read(args.raw), read(args.previous)
    costs = json.loads(args.budget.read_text())["matrix_budget"]
    core = json.loads(args.core.read_text())["core_matrix_bytes"]
    fixed = costs["prelude_bytes"]+costs["coda_and_head_bytes"]
    if (data[-1]["kind"] != "complete" or prior[-1]["kind"] != "complete"
            or data[0]["previous_sha256"]!=digest(args.previous) or data[0]["reference_sha256"]!=prior[0]["reference_sha256"]):
        raise ValueError("incomplete or unrelated panel")
    def keyed(rows, kind, tail=()):
        return {tuple(r[n] for n in ("corpus","i",*tail)):r for r in rows if r["kind"]==kind}
    docs, prevdocs = keyed(data,"document"), keyed(prior,"document")
    arms, original = (keyed(r,"arm",("arm",)) for r in (data,prior))
    diagnostics = keyed(data,"refresh",("mode","k"))
    setup=data[0]
    modes = setup["modes"]
    names = [f"native{d}" for d in (4,5,6,8)]+[f"{m}{k}" for m in modes for k in (1,2)]
    weight=setup["matrix_bytes"]
    qout_per_head = (weight["query"]+weight["attention_out"])//55
    ffn_per_neuron = (weight["ffn_up"]+weight["ffn_down"])//weight["full_ffn"]
    price = {m: weight["input_injection"]+sum(h*qout_per_head+n*ffn_per_neuron for h,n in setup["allocations"][m]) for m in modes}
    if set(docs)!=set(prevdocs) or len(arms)!=len(docs)*len(names) or len(diagnostics)!=len(docs)*len(modes)*2:
        raise ValueError("incomplete document or arm")
    if any(v != (2828390400 if m=="full" else 790732800) for m,v in price.items()):
        raise ValueError("charged matrices do not match the equal-budget design")
    physical=[]
    panels={}
    for corpus in sorted({key[0] for key in docs}):
        keys=sorted(key for key in docs if key[0]==corpus)
        labels=[]
        for key in keys:
            if not all(docs[key][f]==prevdocs[key][f] for f in ("labels","pair","seed","token_sha256")):
                raise ValueError("source or candidate pair changed")
            labels.extend(docs[key]["labels"])
            for name, origin in [(f"native{d}",f"native{d}") for d in (4,5,6,8)]+[("full1","mask15")]:
                x,y=arms[key+(name,)],original[key+(origin,)]
                if x["chosen"]!=y["chosen"] or x["margin"]!=y["margin"] or any(
                        not isclose(a,b,abs_tol=1e-5) for field in ("kl","nll") for a,b in zip(x[field],y[field],strict=True)):
                    raise ValueError("native or full physical endpoint differs")
        def values(name, field):
            return [v for key in keys for v in arms[key+(name,)][field]]
        teacher=values("native8","chosen")
        scores={}
        for name in names:
            top=sum(a==b for a,b in zip(values(name,"chosen"),teacher,strict=True))
            scores[name]=dict(kl=mean(values(name,"kl")),nll=mean(values(name,"nll")),teacher_top=top,teacher_top_rate=top/len(labels))
        final={}
        for m in modes:
            for k in (1,2):
                name=f"{m}{k}"
                v=scores[name]
                mix=native_mixture(scores,v["kl"])
                ratio=(fixed+mix["mean_depth"]*core)/(fixed+4*core+k*price[m])
                nll_excess=v["nll"]-mix["nll"]
                agreement=v["teacher_top_rate"]-mix["teacher_top_rate"]
                energies=[diagnostics[key+(m,k)]["weighted_energy"] for key in keys]
                sums=list(map(sum,zip(*energies,strict=True)))
                final[name]=dict(mixture=mix, logical_ratio=ratio, excess_nll_vs_mix=nll_excess, top_rate_diff_vs_mix=agreement,
                     accepted=ratio>=1.15 and nll_excess<=.05 and agreement>=-.01,
                     per_head_energy_fraction=sums[0]/sums[1] if sums[1] else None,
                     per_neuron_energy_fraction=sums[2]/sums[3] if sums[3] else None,
                     native5_gain_fraction=(scores["native4"]["kl"]-v["kl"])/(scores["native4"]["kl"]-scores["native5"]["kl"]))
                for key in keys:
                    physical.extend(diagnostics[key+(m,k)]["physical_check"])
        panels[corpus]=dict(n=len(labels),documents=len(keys),scores=scores,budget_comparisons=final,
               dense_mixed_vs_delta={str(k):dict(top_disagreements=sum(a!=b for a,b in zip(values(f"spread{k}","chosen"),
                     values(f"dense_mixed{k}","chosen"),strict=True)),mean_teacher_kl_difference=scores[f"spread{k}"]["kl"]-scores[f"dense_mixed{k}"]["kl"]) for k in (1,2)})
    if sum(s["n"] for s in panels.values())!=data[-1]["positions"] or len(physical)!=16:
        raise ValueError("position count or physically sliced checks incomplete")
    return dict(panels=panels,partial_bytes=price,input_statistics_bytes=setup["statistic_bytes"],
            physical_samples=len(physical),max_physical_relative_error={k:max(r[k] for r in physical)
                       for k in ("attention","ffn","head_values","activations")},seconds=data[-1]["seconds"],
            inputs_sha256={str(p):digest(p) for p in (args.raw,args.previous,args.core,args.budget)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","previous","core","budget"):
        p.add_argument(n,type=Path)
    print(json.dumps(process(p.parse_args()),indent=2,allow_nan=False))
