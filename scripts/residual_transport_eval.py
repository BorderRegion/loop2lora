"""Replay physical folds, exact source interventions, and stale-FFN attention on the same prefixes."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from candidate_margins import FourBit
from decode import ContiguousKV
from future_step_fit import token_kl
from future_step_model import document
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from residual_transport import Transport, at_anchors, fingerprint, live_attention, norm, scores, traced
from residual_transport_fit import ARMS


GROUPS = ("A","F","N")


def name(mask):
    return "".join(g for j,g in enumerate(GROUPS) if mask&(1<<j)) or "0"


def short_double(model,data,points,freq):
    """Rebuild the full additive solution by dense host FP64 products, including normalization and rounding."""
    n = 9
    def host(x):
        return x[0,:n].cpu().double().numpy()
    d = data["h5"].shape[-1]
    diag = np.ones(d)
    for block in model.transformer.core_block:
        for layer in (block.norm_2,block.norm_4):
            diag *= layer.weight.cpu().double().numpy()
    adapter = model.transformer.adapter.weight
    channel = np.ascontiguousarray(adapter[:,:d].cpu().double().numpy().T*diag[None,:])
    injection = (host(data["e"])@adapter[:,d:].cpu().double().numpy().T)*diag[None,:]
    h4,h5 = host(data["h4"]),host(data["h5"])
    s5,a5,f5 = [host(points[5][key]) for key in ("s","a","f")]
    def action(v):
        return (v@channel)*s5
    previous = h4
    free = h5.copy()
    corr = {g:np.zeros_like(h5) for g in GROUPS}
    for t in (5,6,7,8):
        s,a,f,out = [host(points[t][key]) for key in ("s","a","f","h")]
        base = previous@channel+injection
        rounding = out-s*base-a-f
        if t==5:
            round5 = rounding
        else:
            free = h5+action(free-h4)
            corr["A"] = action(corr["A"])+a-a5
            corr["F"] = action(corr["F"])+f-f5
            corr["N"] = action(corr["N"])+(s-s5)*base+rounding-round5
        previous = out
    total = free+corr["A"]+corr["F"]+corr["N"]
    relative = float(np.linalg.norm(total-previous)/np.linalg.norm(previous))
    teacher = scores(model,data["h8"][:,:n],freq[:,:n])
    def compare(values):
        h = torch.from_numpy(values).bfloat16().to("musa")[None]
        pred = scores(model,h,freq[:,:n])
        return dict(bf16_hidden_differences=int((h!=data["h8"][:,:n]).sum()),top_differences=int((pred.argmax(-1)!=teacher.argmax(-1)).sum()),
                    maximum_logit_difference=float((pred-teacher).abs().max()))
    raw = compare(total)
    # Exact zeros can retain FP64 addition noise; also disclose the unsnapped readout above.
    snapped = compare(np.where(np.abs(total)<1e-12,0.,total))
    if relative>1e-11 or snapped["maximum_logit_difference"]!=0.:
        raise ValueError(f"Independent double reconstruction failed: {relative}, {snapped}")
    return dict(positions=n,state_relative=relative,raw=raw,zero_tolerance=1e-12,with_numeric_zeros=snapped)


def incremental(model,bank,x,fifth,data,freq,coeff,live):
    n = 9
    caches = {a:ContiguousKV(n) for a in ("physical","live")}
    predicted = {a:[] for a in caches}
    states = {a:[] for a in caches}
    for j in range(n):
        sl = slice(j,j+1)
        point = {k:v[:,sl] for k,v in x.items() if k!="ids"}
        point["ids"] = x["ids"][sl]
        h = bank.candidate(point,"physical",coeff,bank.base(point,"physical"))
        pos = torch.tensor([j],device="musa")
        for a in caches:
            caches[a].begin(1)
        states["physical"].append(h)
        predicted["physical"].append(model.predict_from_latents(h,cache_position=pos,past_key_values=caches["physical"]).logits[0])
        h = data["h5"][:,sl]
        with ExitStack() as hooks:
            for block,old in zip(model.transformer.core_block,fifth["mlp"],strict=True):
                hooks.enter_context(patch.object(block.mlp,"forward",lambda value,buf=old[:,sl]:buf))
            for t in (6,7,8):
                h = step(model,h,data["e"][:,sl],model.freqs_cis[:,j:j+1],t,caches["live"])
        states["live"].append(h)
        predicted["live"].append(model.predict_from_latents(h,cache_position=pos,past_key_values=caches["live"]).logits[0])
    result = {}
    physical = bank.candidate(x,"physical",coeff,bank.base(x,"physical"))
    for a,full in (("physical",physical),("live",live[8])):
        target = scores(model,full,freq)[:n].log_softmax(-1)
        lp = torch.cat(predicted[a]).float().log_softmax(-1)
        layers = sorted(caches[a].tensors)
        if layers!=([-2,-1] if a=="physical" else [-2,-1]+list(range(22,34))):
            raise ValueError(f"Unexpected cache indices for {a}: {layers}")
        result[a] = dict(layers=layers,bytes=caches[a].bytes(),positions=n,
                         state_relative=norm(torch.cat(states[a],1).float()-full[:,:n].float())/norm(full[:,:n]),
                         kl=float(token_kl(target,lp).mean()),matches=int((lp.argmax(-1)==target.argmax(-1)).sum()))
    return result


@torch.inference_mode()
def main(args):
    start = perf_counter()
    cap,fit = read(args.capture),json.loads(args.fit.read_text())
    old = dict(np.load(args.reference,allow_pickle=False))
    if (fit["hashes"][str(args.capture)]!=digest(args.capture) or fit["hashes"][str(args.protocol)]!=digest(args.protocol)
            or read(args.reference.parent/"eval.jsonl")[-1]["rows_sha"]!=digest(args.reference)):
        raise ValueError("Changed fit, evaluation or original panel")
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    four = FourBit(model)
    bank = Transport(model,fit["centers"])
    if fit["bank_sha"]!=[[fingerprint(w) for w in pair] for pair in bank.banks]:
        raise ValueError("Regenerated polynomial bank changed")
    coeff = {a:fit["fits"][a]["coeff"] for a in ARMS}
    frames = []
    with (args.out/"eval.jsonl").open("x",buffering=1) as log, four.apply():
        def emit(**r):
            log.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=fit["revision"],hashes={str(p):digest(p) for p in
             (args.capture,args.fit,args.protocol,args.reference,Path(__file__),Path(__file__).with_name("residual_transport.py"))})
        for rec in cap[1:-1]:
            domain,i,n = rec["domain"],rec["i"],rec["positions"]
            if domain=="fit":
                continue
            fields = ("e","h4","h5","h6","h7","h8","bf8","y6","y8","label")
            d = {k:v[None].to("musa") for k,v in document(args.scratch,rec,fields).items()}
            freq = model.freqs_cis[:,:n]
            fifth,x = at_anchors(model,d,rec["seed"],freq)
            ids = bank.ids(x["s"])
            x["ids"] = ids
            teachers = model.lm_head(d["bf8"][0]).float().log_softmax(-1)
            q = {t:model.lm_head(d[f"y{t}"][0]).float().log_softmax(-1) for t in (6,8)}
            y,lab = teachers.argmax(-1),d["label"][0]
            five_logits = scores(model,d["h5"],freq)
            best_other = five_logits.clone()
            best_other.scatter_(1,y[:,None],-torch.inf)
            other = best_other.argmax(-1)
            at = torch.arange(n,device="musa")
            vocab = torch.arange(five_logits.size(-1),device="musa")
            score5 = five_logits[at,y,None]
            ranks = 1+((five_logits>score5)|((five_logits==score5)&(vocab[None,:]<y[:,None]))).sum(-1)
            row = dict(domain=np.full(n,domain),document=np.full(n,i,np.int16),position=np.arange(n,dtype=np.int16),
                       teacher=y.cpu().numpy().astype(np.int32),target=lab.cpu().numpy().astype(np.int32),
                       challenger=other.cpu().numpy().astype(np.int32),teacher_rank5=ranks.cpu().numpy().astype(np.int32),
                       bin=ids.cpu().numpy().astype(np.int8),scale=x["s"].flatten().cpu().numpy())
            def measure(label,h,t):
                logits = scores(model,h,freq)
                lp = logits.log_softmax(-1)
                row[label+"__top"] = logits.argmax(-1).cpu().numpy().astype(np.int32)
                row[label+"__kl"] = token_kl(teachers,lp).cpu().numpy()
                row[label+"__target_kl"] = token_kl(q[t],lp).cpu().numpy()
                row[label+"__nll"] = (-lp[at,lab]).cpu().numpy()
                row[label+"__margin"] = (logits[at,y]-logits[at,other]).cpu().numpy()
            for t in (4,5,6,8):
                measure("native"+str(t),d[f"h{t}"],6 if t==6 else 8)
            live = live_attention(model,fifth,d["e"],freq)
            for t in (6,8):
                measure(f"live{t}",live[t],t)
            bin_s = bank.centers[ids].reshape_as(x["s"])
            for arm in ARMS:
                base = bank.base(x,arm)
                mixed = coeff[arm][0]*x["da"].float()+coeff[arm][1]*x["df"].float()
                delta = x["d"].float()
                if arm=="sources":
                    first = torch.zeros_like(delta)
                elif arm=="sign":
                    first = bank.sign*bank.action(bank.sign*delta,bin_s)
                else:
                    first = bank.action(delta,bin_s)
                measure(arm+"6",(x["h5"].float()+first+mixed).bfloat16(),6)
                measure(arm+"8",bank.candidate(x,arm,coeff[arm],base),8)
                if arm=="physical":
                    measure("carrier8",base.bfloat16(),8)
                    measure("carrier6",(x["h5"].float()+first).bfloat16(),6)
            previous = d["h5"]
            free = previous.float()
            corr = {g:torch.zeros_like(free) for g in GROUPS}
            _,round5 = bank.decompose(d["e"],d["h4"],fifth)
            inj = F.linear(d["e"].float(),bank.injection)
            worst_round,worst_id,worst_total = 0.,0.,0.
            audits = {5:fifth} if i==0 else {}
            for t in (6,7,8):
                cur = traced(model,previous,d["e"],freq,t)
                if i==0:
                    audits[t] = cur
                if not torch.equal(cur["h"],d[f"h{t}"]):
                    raise ValueError(f"Depth {t} no longer reproduces E202")
                defect = cur["h"].float()-d["h5"].float()-bank.action(previous.float()-d["h4"].float(),x["s"])
                add = dict(A=cur["a"]-fifth["a"],F=cur["f"]-fifth["f"])
                add["N"] = defect-add["A"]-add["F"]
                _,round_cur = bank.decompose(d["e"],previous,cur)
                separate = ((cur["s"]-fifth["s"])/bank.pivot)*(F.linear(previous.float(),bank.m)+inj)+round_cur-round5
                worst_id = max(worst_id,norm(separate-add["N"])/max(norm(defect),1e-10))
                worst_round = max(worst_round,norm(round_cur)/norm(cur["h"]))
                free = d["h5"].float()+bank.action(free-d["h4"].float(),x["s"])
                for g in GROUPS:
                    corr[g] = bank.action(corr[g],x["s"])+add[g]
                if t in (6,8):
                    rebuilt = free+corr["A"]+corr["F"]+corr["N"]
                    worst_total = max(worst_total,norm(rebuilt-cur["h"].float())/norm(cur["h"]))
                    for mask in range(8):
                        if mask&4:
                            # N contains rounding. Remove precisely the omitted writes from the native BF16 endpoint.
                            state = cur["h"].float()
                            for j,g in enumerate(("A","F")):
                                if not mask&(1<<j):
                                    state = state-corr[g]
                        else:
                            state = free
                            for j,g in enumerate(("A","F")):
                                if mask&(1<<j):
                                    state = state+corr[g]
                        measure(f"true{name(mask)}_{t}",state.bfloat16(),t)
                previous = cur["h"]
            # Compare the literal binned recurrence with the explicitly materialized BF16 coefficient matrix.
            disp = x["d"].float()
            power = torch.zeros_like(disp)
            for _ in range(3):
                disp = bank.action(disp,bin_s)
                power += disp
            table = bank.table(x["d"],ids,0,"physical")
            lookup_round = norm(power-table)/max(norm(power),1e-10)
            ix = (old["domain"]==domain)&(old["document"]==i)
            np.testing.assert_array_equal(old["teacher"][ix],row["teacher"])
            ref_error,restored = 0.,{}
            for t in (4,5,6,8):
                key = f"native{t}"
                np.testing.assert_array_equal(row[key+"__top"],old[key+"__top"][ix])
                for met in ("kl","nll"):
                    ref_error = max(ref_error,float(np.abs(row[key+"__"+met]-old[key+"__"+met][ix]).max()))
                if t in (6,8):
                    pref = f"trueAFN_{t}"
                    restored[t] = dict(top_differences=int((row[pref+"__top"]!=row[key+"__top"]).sum()),
                                       max_kl_difference=float(np.abs(row[pref+"__kl"]-row[key+"__kl"]).max()))
            if (ref_error>2e-5 or worst_id>1e-4 or worst_total>1e-4 or lookup_round>.025
                    or any(not np.isfinite(v).all() for v in row.values() if v.dtype.kind=="f")):
                raise ValueError(f"Reference or source algebra failed: {ref_error}, {worst_id}, {worst_total}, {lookup_round}")
            cache = incremental(model,bank,x,fifth,d,freq,coeff["physical"],live) if i==0 else None
            double = short_double(model,d,audits,freq) if i==0 else None
            if any(v["top_differences"] or v["max_kl_difference"] for v in restored.values()):
                raise ValueError("Native-anchored intervention changed the full endpoint")
            frames.append(row)
            peak = torch.musa.max_memory_allocated()
            emit(kind="document",domain=domain,i=i,token_sha=rec["token_sha"],positions=n,restored=restored,
                 reference_error=ref_error,round_relative=worst_round,independent_defect=worst_id,
                 total_relative=worst_total,lookup_round=lookup_round,cache=cache,double=double,elapsed=perf_counter()-start)
            if peak>30*2**30 or perf_counter()-start>150:
                raise RuntimeError("Evaluation exceeded registered limit")
        dest = args.out/"positions.npz"
        if sum(len(v["domain"]) for v in frames)!=4352:
            raise ValueError("Incomplete held/validation replay")
        with dest.open("xb") as f:
            np.savez_compressed(f,**{k:np.concatenate([r[k] for r in frames]) for k in frames[0]})
        sync("musa")
        emit(kind="complete",positions=4352,sha=digest(dest),seconds=perf_counter()-start,peak_bytes=peak)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","scratch","protocol","fit","reference","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
