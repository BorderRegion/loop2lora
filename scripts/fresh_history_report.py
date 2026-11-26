"""Audit the factorial history intervention and charge actual versus subsidized KV writes."""

import argparse
import json
from pathlib import Path
from statistics import mean

from distributed_refresh_report import native_mixture
from logit_direction import digest, read


def prices(spec, model):
    heads=220 if spec["all_queries"] else 55
    ncomp=len(spec["components"])
    written=(55 if spec["selected"] else 220)*ncomp
    qout=(model["query"]+model["attention_out"])//55
    branch=(model["ffn_up"]+model["ffn_down"])//17920
    base=model["input_injection"]+heads*qout+4*spec["neurons"]*branch
    return dict(consumer_weights=base,producer_weights=written*(model["query"]//55),
                total=base+written*(model["query"]//55),new_kv_payload_per_token=written*96*2)


def report(args):
    data,prev=read(args.raw),read(args.previous)
    if (data[-1]["kind"]!="complete" or prev[-1]["kind"]!="complete" or
            data[0]["previous_sha256"]!=digest(args.previous) or data[0]["reference_sha256"]!=prev[0]["reference_sha256"]):
        raise ValueError("different panel")
    def index(rows,kind,*extra):
        return {tuple(r[k] for k in ("corpus","i",*extra)):r for r in rows if r["kind"]==kind}
    panel,old=index(data,"document"),index(prev,"document")
    arms,oldarms=index(data,"arm","arm"),index(prev,"arm","arm")
    histories=index(data,"history","plan","k")
    plans=data[0]["plans"]
    charged={name:prices(spec,data[0]["matrix_bytes"]) for name,spec in plans.items()}
    for name in ("anchor","write_k","write_v","write_kv","shifted_kv"):
        if charged[name]["total"]!=790732800:
            raise ValueError("budget mismatch")
    c=json.loads(args.core.read_text())["core_matrix_bytes"]
    budget=json.loads(args.fixed.read_text())["matrix_budget"]
    fixed=budget["prelude_bytes"]+budget["coda_and_head_bytes"]
    if (charged["full"]["total"]!=c or set(panel)!=set(old)
            or len(arms)!=len(panel)*(4+2*len(plans)) or len(histories)!=len(panel)*2*len(plans)):
        raise ValueError("missing queries or endpoint")
    panels={}
    sliced=[]
    for corpus in sorted({k[0] for k in panel}):
        keys=sorted(k for k in panel if k[0]==corpus)
        for k in keys:
            if any(panel[k][f]!=old[k][f] for f in ("labels","token_sha256","pair","seed")):
                raise ValueError("token mismatch")
            for a,b in [(f"native{d}",f"native{d}") for d in (4,5,6,8)]+[
                       ("anchor1","spread1"),("anchor2","spread2"),("full1","native5"),("full2","native6")]:
                r,s=arms[k+(a,)],oldarms[k+(b,)]
                if any(r[f]!=s[f] for f in ("chosen","margin")) or any(
                        abs(x-y)>1e-5 for f in ("kl","nll") for x,y in zip(r[f],s[f],strict=True)):
                    raise ValueError("original control differs")
        def values(arm, field):
            return [x for k in keys for x in arms[k+(arm,)][field]]
        teacher=values("native8","chosen")
        n=len(teacher)
        stats={}
        for a in [f"native{d}" for d in (4,5,6,8)]+[f"{name}{s}" for name in plans for s in (1,2)]:
            top=sum(x==y for x,y in zip(values(a,"chosen"),teacher,strict=True))
            stats[a]=dict(kl=mean(values(a,"kl")),nll=mean(values(a,"nll")),teacher_top=top,teacher_top_rate=top/n)
        comp={}
        for name,spec in plans.items():
            price=charged[name]
            for steps in (1,2):
                a=f"{name}{steps}"
                s=stats[a]
                mix=native_mixture(stats,s["kl"])
                native_cost=fixed+c*mix["mean_depth"]
                ratio=native_cost/(fixed+4*c+steps*price["total"])
                ideal=native_cost/(fixed+4*c+steps*price["consumer_weights"])
                nll=s["nll"]-mix["nll"]
                top_diff=s["teacher_top_rate"]-mix["teacher_top_rate"]
                comp[a]=dict(mixture=mix,ratio=ratio,free_kv_ratio=ideal,excess_nll=nll,top_rate_difference=top_diff,
                             passes=ratio>=1.15 and nll<=.05 and top_diff>=-.01)
                rows=[histories[k+(name,steps)] for k in keys]
                for r in rows:
                    sliced.extend(r["checks"])
                if spec["selected"]:
                    fresh,total,uniform,picks,self_mass,heads=map(sum,zip(*(r["coverage_counts"] for r in rows),strict=True))
                    if not (0<=fresh<=total and 0<=uniform<=picks and 0<=self_mass<=heads):
                        raise ValueError("noncausal or invalid weighted coverage")
                    comp[a]["coverage"]=dict(past_attention=fresh/total,uniform_past=uniform/picks,self_mass=self_mass/heads)
        effects={}
        for steps in (1,2):
            k0,kk,vv,both=(stats[f"{a}{steps}"]["kl"] for a in ("anchor","new_k","new_v","new_kv"))
            effects[steps]=dict(key_gain=k0-kk,value_gain=k0-vv,both_gain=k0-both,
                                interaction_extra=(k0-both)-(k0-kk)-(k0-vv))
        panels[corpus]=dict(n=n,stats=stats,comparison=comp,factorial=effects)
    if sum(p["n"] for p in panels.values())!=data[-1]["positions"] or sum(r["reads"] for r in sliced)!=256:
        raise ValueError("incomplete physical checks or text")
    return dict(panels=panels,physical_weights_and_kv=charged,checked_head_prefixes=sum(r["reads"] for r in sliced),
                sliced_max_error=list(map(max,zip(*(r["max_relative"] for r in sliced),strict=True))),
                process_s=data[-1]["seconds"],inputs_sha256={str(p):digest(p) for p in (args.raw,args.previous,args.core,args.fixed)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","previous","core","fixed"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(p.parse_args()),indent=2,allow_nan=False))
