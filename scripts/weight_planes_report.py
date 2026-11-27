"""Check the stored planes independently and price recurrence with changing quantizers."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr

from coda_margin_dynamics import metrics
from completion_frontier import baseline_curve
from logit_direction import digest, read
from source_additivity import affordable_kl, min_cost


def prior_thresholds(legacy,boundary):
    results={}
    for name in ("wiki32","pg1932"):
        arms=legacy[name]["arms"]
        curve=baseline_curve({k:v["kl"] for k,v in arms.items()},
                             {k:boundary/1e9+v["weight_MB"]/1000 for k,v in arms.items()})
        out={}
        for d in (12,16,20,24,28,32):
            low,high=(arms[f"q{b}_{d}"] for b in (3,4))
            c=boundary/1e9+low["weight_MB"]/1000
            target=affordable_kl(1.15*c,curve)
            out[d]=dict(fourbit_at_threebit_cost_ratio=min_cost(high["kl"],curve)/c,
                        required_kl=target, required_fraction=(low["kl"]-target)/(low["kl"]-high["kl"]))
        results[name]=out
    return results


def audit(setup):
    a,b,m=(np.asarray(x) for x in setup["tables"])
    for r in setup["sampled_packing"]:
        planes=[bytes.fromhex(v) for v in r["planes_hex"]]
        base,hi,lo=planes
        two=np.array([(byte>>(off*2))&3 for byte in base for off in range(4)],dtype=np.uint8)
        decode=lambda x:np.array([(byte>>bit)&1 for byte in x for bit in range(8)],dtype=np.uint8)
        i,j=decode(hi),decode(lo)
        code=4*two+2*i+j
        ab=(a[2*two+i]+b[2*two+j])/2
        if (sha256(code.tobytes()).hexdigest()!=r["code_sha256"] or np.max(np.abs(ab-m[code]))>1e-14
                or 8*(len(base)+len(hi))!=3*len(code) or 8*sum(map(len,planes))!=4*len(code)):
            raise ValueError("host-only bitplane verification failed")


def gaussian_price(setup, quantizers):
    """Exact scalar distortion for this fixed partition under its Gaussian design distribution."""
    def moments(levels):
        edges=np.r_[-np.inf,(levels[1:]+levels[:-1])/2,np.inf]
        density=np.exp(-edges**2/2)/np.sqrt(2*np.pi)
        edge_term=np.zeros_like(edges)
        finite=np.isfinite(edges)
        edge_term[finite]=edges[finite]*density[finite]
        p=np.diff(ndtr(edges))
        return p,density[:-1]-density[1:],p+edge_term[:-1]-edge_term[1:]
    a,b,mid=(np.asarray(v) for v in setup["tables"])
    p,m1,m2=moments(mid)
    ours=lambda levels:float((m2-2*levels*m1+levels**2*p).sum())
    ix=np.arange(16)
    ids_a,ids_b=ix//2,2*(ix//4)+ix%2
    va,vb=a[ids_a],b[ids_b]
    half=(va-vb)*.5
    raw_var=float(p@half**2)
    centered=half.copy()
    for g in range(4):
        s=slice(4*g,4*g+4)
        centered[s]-=np.average(half[s],weights=p[s])
    lower=float(p@centered**2)
    static=ours(mid)
    actual=.5*(ours(va)+ours(vb))
    if abs(actual-static-raw_var)>1e-12:
        raise ValueError("phase distortion identity failed")
    baseline={}
    for n in (3,4):
        pos=np.asarray(quantizers[str(n)])
        levels=np.r_[-pos[::-1],pos]
        pp,first,second=moments(levels)
        baseline[n]=float((second-2*levels*first+pp*levels**2).sum())
    conditional=[]
    for labels in (ids_a,ids_b):
        lookup=np.bincount(labels,weights=m1)/np.bincount(labels,weights=p)
        conditional.append(ours(lookup[labels]))
    return dict(mean4_mse=static,ordinary_mse=baseline,phase_pair_mse=actual,
                phase_disagreement=raw_var,minimum_phase_mse_with_same_exact_mean=static+lower,
                best_per_phase_mse_without_mean_constraint=conditional,
                min_exact_mean_over_ordinary_threebit=(static+lower)/baseline[3])


def run(args):
    raw=read(args.raw)
    ref=read(args.reference)
    prior=json.loads(args.costs.read_text())
    old=json.loads(args.old_frontier.read_text())
    code_source=args.old_frontier.with_suffix(".jsonl")
    with code_source.open() as stream:
        quantizers=json.loads(next(stream))["codebooks"]
    setup=raw[0]
    docs=[r for r in raw if r["kind"]=="document"]
    ids=[r for r in ref if r["kind"]=="document" and r["corpus"]!="train" and r["i"]<4]
    if (raw[-1]["kind"]!="complete" or setup["reference_sha256"]!=digest(args.reference)
            or setup["script_sha256"]!=digest(args.capture) or setup["protocol_sha256"]!=digest(args.protocol)
            or setup["revision"]!=prior["revision"] or len(docs)!=8
            or any(r["token_sha256"]!=q["token_sha256"] for r,q in zip(docs,ids,strict=True))):
        raise ValueError("missing evidence or mismatched corpus")
    audit(setup)
    core=prior["prices"]["late5"]-prior["prices"]["late4"]
    boundary=prior["prices"]["late4"]-4*core
    count,groups,adapter=setup["weights"],setup["groups"],setup["adapter_bytes"]
    if adapter+2*count!=core:
        raise ValueError("matrix inventory changed")
    cost={}
    all_names=list(docs[0]["metrics"])
    ordinary=[n for n in all_names if n.split("_")[0] in ("q3","q4","bf16","mean4")]
    tested=[n for n in all_names if n not in ordinary]
    for name in all_names:
        method,depth=name.split("_")
        bits=4 if method in ("mean4","q4") else 3
        step=core if method=="bf16" else adapter+count*bits/8+2*groups
        cost[name]=int(boundary+int(depth)*step)
    gb={n:c/1e9 for n,c in cost.items()}
    stats,threshold,econ,pairs,other={},{},{},{},{}
    doc_samples=np.array(list(product(range(4),repeat=4)))
    for dom in ("wiki_test","pg19"):
        rows=[r for r in docs if r["corpus"]==dom]
        teacher=np.concatenate([r["metrics"]["bf16_32"]["chosen"] for r in rows])
        stats[dom]={}
        for n in all_names:
            vec={k:np.concatenate([r["metrics"][n][k] for r in rows]) for k in ("kl","nll","chosen")}
            stats[dom][n]=metrics(vec,teacher)
        curve=baseline_curve({n:stats[dom][n]["kl"] for n in ordinary},gb)
        threshold[dom]={}
        for d in (12,16):
            l,h=(stats[dom][f"q{b}_{d}"]["kl"] for b in (3,4))
            target=affordable_kl(1.15*gb[f"q3_{d}"],curve)
            threshold[dom][d]=dict(needed_kl=target,needed_fraction=(l-target)/(l-h),
                                    mean4_gap=stats[dom][f"mean4_{d}"]["kl"]-h)
        econ[dom]={}
        other[dom]={}
        for n in tested:
            method,depth=n.split("_")
            q=stats[dom][n]["kl"]
            l,h=(stats[dom][f"q{b}_{depth}"]["kl"] for b in (3,4))
            econ[dom][n]=dict(equal_kl_ratio=min_cost(q,curve)/gb[n],recovered_fraction=(l-q)/(l-h))
            other[dom][n]=float(np.mean([r["metrics"][n]["kl_to_mean4"] for r in rows]))
        pairs[dom]={}
        for d in (12,16):
            gain=np.array([np.mean(r["metrics"][f"grouped_{d}"]["kl"])-np.mean(r["metrics"][f"ABBA_{d}"]["kl"]) for r in rows])
            means=gain[doc_samples].mean(1)
            pairs[dom][d]=dict(mean=float(gain.mean()),per_doc=gain.tolist(),descriptive_interval=np.quantile(means,[.025,.975]).tolist())
    def vector(n):
        return np.array([v for d in ("wiki_test","pg19") for v in (stats[d][n]["kl"],stats[d][n]["nll"],1-stats[d][n]["matches"]/256)])
    matched={}
    for n in tested:
        excess=np.stack([vector(k)-vector(n) for k in ordinary],axis=1)
        sol=linprog([gb[k] for k in ordinary],A_ub=excess,b_ub=np.zeros(6),
                    A_eq=np.ones((1,len(ordinary))),b_eq=[1],bounds=(0,1),method="highs")
        if not sol.success and sol.status!=2:
            raise ValueError(sol.message)
        matched[n]=dict(feasible=sol.success)
        if sol.success:
            if np.max(excess@sol.x)>1e-7:
                raise ValueError("ordinary mixture misses target")
            matched[n].update(ratio=float(sol.fun/gb[n]),weights={k:float(v) for k,v in zip(ordinary,sol.x) if v>1e-8})
    return dict(revision=setup["revision"],wiki_revision=setup["wiki_revision"],
                hashes={n:digest(getattr(args,n)) for n in ("raw","reference","costs","old_frontier","protocol","capture")},
                seconds=raw[-1]["seconds"],prepare_seconds=setup["prepare_seconds"],fixed_boundary_bytes=boundary,
                total_code_and_scale_storage_bytes=int(count*4/8+2*groups),
                threebit_code_and_scale_read_bytes=int(count*3/8+2*groups),prices=cost,
                max_bf16_mean_weight_difference=max(v["bf16_mean_relative"] for v in setup["sampled_packing"]),
                posthoc_gaussian_scalar_diagnostic=gaussian_price(setup,quantizers),codebook_source_sha256=digest(code_source),
                preregistered_economics=prior_thresholds(old,boundary),domains=stats,targets=threshold,
                matched_kl=econ,common_six_metrics=matched,kl_to_own_mean4=other,paired_abba_over_grouped=pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("raw","reference","costs","old_frontier","protocol","capture"):
        p.add_argument(f,type=Path)
    print(json.dumps(run(p.parse_args()),separators=(",",":"),allow_nan=False))
