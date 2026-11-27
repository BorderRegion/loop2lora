"""Solve the scalar interpolation problem exactly for the stored full-rank readout directions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from safetensors import safe_open
from scipy.optimize import brentq
from scipy.special import logsumexp
import torch
from torch.nn import functional as F

from binary_vocabulary_fold import group_stats,output
from logit_direction import digest,read
from quantized_membership_report import cut,raw_metrics,summarize
from source_additivity import min_cost
from sparse_score_bound import from_bits,logprob


def cpu_bf(x):
    return torch.from_numpy(np.ascontiguousarray(x.view(np.int16))).view(torch.bfloat16)


def scores(h,w):
    return F.linear(h,w).contiguous().view(torch.int16).numpy().view(np.uint16)


def gradient(a,hist):
    lp,v,mean=hist
    s=lp+a*v
    z=logsumexp(s)
    return float(np.exp(s-z)@v-mean)


def root(derivative):
    lo,hi=-1.,1.
    for _ in range(60):
        if derivative(lo)<=0<=derivative(hi):
            break
        lo*=2
        hi*=2
    else:
        raise ValueError("failed to bracket convex minimum")
    center=brentq(derivative,lo,hi,xtol=1e-11)
    return center,max(center-lo,hi-center)*abs(derivative(center))+3e-11


def histogram(r4,d,r8):
    p,q=np.exp(logprob(r4)),np.exp(logprob(r8))
    v,groups=np.unique(d,return_inverse=True)
    P=np.bincount(groups,weights=p)
    Q=np.bincount(groups,weights=q)
    return (np.log(P),v,float(Q@v)),groups,P,Q


def inputs(cap,scratch,source,reference,teacher_path):
    data={"validation":[],"held":[]}
    teacher=[]
    identity=[]
    for rec in cap[1:-1]:
        if rec["domain"]=="fit":
            continue
        path=scratch/rec["file"]
        if digest(path)!=rec["raw_sha256"]:
            raise ValueError("changed feature archive")
        test=rec["domain"]!="validation"
        key=rec["domain"],rec["i"]
        if test:
            src=source[key]
            if rec["token_sha256"]!=src["token_sha256"]:
                raise ValueError("different document")
            chosen=src["positions"]
            srcpath=teacher_path/src["file"]
            if digest(srcpath)!=src["file_sha256"]:
                raise ValueError("teacher fingerprint differs")
            with np.load(srcpath,allow_pickle=False) as f:
                teacher.append(f["bits"][:,2].copy())
            identity.extend([(*key,t) for t in chosen])
        else:
            chosen=slice(None)
        with np.load(path,allow_pickle=False) as f:
            doc={k:cpu_bf(f[k][chosen]) for k in f.files if k!="target"}
        data["held" if test else "validation"].append(doc)
    expected=list(zip(reference["domain"],reference["document"],reference["position"],strict=True))
    if identity!=expected:
        raise ValueError("unmatched E183 positions")
    combined={phase:{k:torch.cat([d[k] for d in docs]) for k in docs[0]} for phase,docs in data.items()}
    return combined,np.concatenate(teacher)


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    cap,fit,manifest=read(args.capture),read(args.fit),read(args.teacher_capture)
    prev=json.loads(args.previous.read_text())
    sup=json.loads(args.quant_report.read_text())
    reference=np.load(args.metrics,allow_pickle=False)
    if (prev["hashes"].get(str(args.metrics))!=digest(args.metrics)
            or prev["hashes"].get(str(args.fit))!=digest(args.fit)
            or prev["hashes"].get(str(args.capture))!=digest(args.capture)
            or prev["hashes"].get(str(args.quant_report))!=digest(args.quant_report)):
        raise ValueError("source evidence changed")
    sources={(r["corpus"],r["i"]):r for r in manifest if r["kind"]=="document"}
    data,held_teacher=inputs(cap,args.scratch,sources,reference,args.teachers)
    checkpoints={r["arm"]:r for r in fit if r["kind"]=="weights"}
    index=args.model/"model.safetensors.index.json"
    part=json.loads(index.read_text())["weight_map"]["lm_head.weight"]
    with safe_open(args.model/part,framework="pt",device="cpu") as opened:
        w=opened.get_tensor("lm_head.weight").bfloat16().contiguous()
    head_sha=sha256(memoryview(w.view(torch.int16).numpy())).hexdigest()
    raw={k:scores(d["shallow"],w) for k,d in data.items()}
    valid_teacher=scores(data["validation"]["teacher"],w)
    labels=reference["target"]
    tops=reference["teacher_top"]
    errors=[]
    disagreements=0
    scores_by_arm={}
    scales={}
    largest_gap=0.
    for arm,feature,stored in (("lens","shallow","lens"),("last","last","last"),
                                ("temporal","temporal","temporal"),("shifted","shifted","temporal")):
        path=args.scratch/checkpoints[stored]["file"]
        if digest(path)!=checkpoints[stored]["sha256"]:
            raise ValueError("different saved ridge map")
        with np.load(path,allow_pickle=False) as archive:
            matrix=cpu_bf(archive["matrix"])
            bias,center,inverse=(torch.from_numpy(archive[k]) for k in ("bias","center","inverse"))
        def update(doc,k):
            x=((doc[k].float()-center)*inverse).bfloat16()
            return F.linear(x,matrix).float()+bias
        def corrected(doc,delta,a):
            return scores((doc["shallow"].float()+a*delta).bfloat16(),w)
        if arm!="shifted":
            v=data["validation"]
            unit=corrected(v,update(v,feature),1.)
            hist=[]
            for p0,p1,target in zip(raw["validation"],unit,valid_teacher,strict=True):
                r4=from_bits(p0)
                h,_,_,_=histogram(r4,from_bits(p1)-r4,from_bits(target))
                hist.append(h)
            def mean_grad(a):
                return float(np.mean([gradient(a,h) for h in hist]))
            chosen,slack=root(mean_grad)
            scales[arm]=dict(selected=chosen,validation_max_error=slack)
            del hist,unit
        else:
            chosen=scales["temporal"]["selected"]
            scales[arm]=dict(selected=chosen,source="temporal")
        held=data["held"]
        change=update(held,feature)
        unit=corrected(held,change,1.)
        actual=corrected(held,change,chosen)
        records=[]
        for j,(r0,r1,rtrue,ractual) in enumerate(zip(raw["held"],unit,held_teacher,actual,strict=True)):
            r4,r8=from_bits(r0),from_bits(rtrue)
            lp,lq=logprob(r4),logprob(r8)
            p,q=np.exp(lp),np.exp(lq)
            d=from_bits(r1)-r4
            h,groups,P,Q=histogram(r4,d,r8)
            if h[1].size==1:
                optimum,slack=0.,0.
            else:
                optimum,slack=root(lambda a:gradient(a,h))
            largest_gap=max(largest_gap,slack)
            base=raw_metrics(lp,lq,q,labels[j])
            if arm=="lens":
                errors.append(abs(base["kl"]-reference["merged_q4_phase__kl"][j]))
                disagreements+=int(base["top"]!=reference["merged_q4_phase__top"][j])
            mask,info=cut(h[1],groups,P,Q)
            st=group_stats(mask,lp,p,q,labels[j])
            best=output(base,st,st["oracle_delta"])
            if abs(base["kl"]-best["kl"]-info)>1e-9:
                raise ValueError("binary projection failed")
            ids=groups[np.random.default_rng(186000+j).permutation(len(q))]
            _,wrong=cut(h[1],ids,np.bincount(ids,weights=p),np.bincount(ids,weights=q))
            feasible=raw_metrics(logprob(r4+optimum*d),lq,q,labels[j])
            records.append(dict(step=optimum,lower=feasible["kl"]-slack,unit=raw_metrics(logprob(r4+d),lq,q,labels[j]),
                oracle=feasible,global_logit=raw_metrics(logprob(r4+chosen*d),lq,q,labels[j]),
                global_hidden=raw_metrics(logprob(from_bits(ractual)),lq,q,labels[j]),
                binary=best,permuted_binary_kl=base["kl"]-wrong))
        scores_by_arm[arm]=records
        print("evaluated stored terminal direction",arm,round(perf_counter()-start,1),file=sys.stderr,flush=True)
    if largest_gap>1e-7 or np.mean(errors)>.0001 or max(errors)>.015:
        raise ValueError("scalar certificate or CPU baseline exceeds its declared numerical scope")
    rows={k:reference[k] for k in ("domain","document","position","target","teacher_top")}
    for arm,records in scores_by_arm.items():
        for key in ("step","lower","permuted_binary_kl"):
            rows[arm+"_"+key]=np.array([r[key] for r in records])
        for m in ("unit","oracle","global_logit","global_hidden","binary"):
            for k in ("kl","nll","top"):
                rows[f"{arm}_{m}__{k}"]=np.array([r[m][k] for r in records])
    with args.rows.open("xb") as f:
        np.savez_compressed(f,**rows)
    report={}
    for domain in ("wiki_test","pg19"):
        mask=rows["domain"]==domain
        baseline=sup["domains"][domain]["metrics"]
        fixed=sorted((sup["prices"][n],z["kl"]) for n,z in baseline.items()
                     if "oracle" not in n and not n.startswith("ideal"))
        stats=summarize(rows,domain,tops)
        diagnostic={}
        for arm in scores_by_arm:
            price=prev["active_price"][arm]
            lower=float(rows[arm+"_lower"][mask].mean())
            paid_global=stats[arm+"_global_hidden"]["kl"]
            diagnostic[arm]=dict(globally_selected_ratio=min_cost(paid_global,fixed)/price,
                 oracle_scalar_price_bound=min_cost(lower,fixed)/price,
                 oracle_binary_ratio=min_cost(stats[arm+"_binary"]["kl"],fixed)/price,
                 random_binary_kl=float(rows[arm+"_permuted_binary_kl"][mask].mean()),
                 step_quantiles=np.quantile(rows[arm+"_step"][mask],[.1,.5,.9]).tolist())
        report[domain]=dict(metrics=stats,diagnostic=diagnostic)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak>5*2**30 or args.rows.stat().st_size>2*2**20:
        raise MemoryError("registered cap exceeded")
    print(json.dumps(dict(revision=prev["revision"],wiki_revision=prev["wiki_revision"],domains=report,
        common_validation_steps=scales,scalar_max_certificate_width=largest_gap,head_sha256=head_sha,
        cpu_baseline_mean_kl_diff=float(np.mean(errors)),cpu_baseline_max_kl_diff=max(errors),
        cpu_baseline_argmax_differences=disagreements,seconds=perf_counter()-start,peak_bytes=peak,
        hashes={str(p):digest(p) for p in (args.capture,args.fit,args.previous,args.quant_report,args.metrics,
            args.teacher_capture,args.protocol,args.rows,Path(__file__))}),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","scratch","capture","fit","previous","quant_report","metrics","teacher_capture",
                 "teachers","protocol","rows"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
