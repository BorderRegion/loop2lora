"""Replay both live and teacher-supplied measurements with the unrestricted output map."""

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
from future_step_fit import token_kl
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from residual_transport import fingerprint, scores
from sampled_core import decode, encode, modules, sample_doc, teacher
from sampled_core_eval import independent
from sampled_core_replay import SampledCore


class FullWrite:
    def __init__(self,weights,prior):
        self.weights = weights
        self.prior = prior

    def __call__(self,response,anchor,gain):
        if gain not in (0.,1.):
            raise ValueError("Unregistered completion strength")
        ds = (response.float()-anchor.response.float()).bfloat16()
        change = F.linear(ds,self.weights if gain else self.prior)
        return (anchor.write.float()+change.float()).bfloat16()


def geometry(net,heads,anchors,true):
    stages = []
    for site,head,a,b in zip(net.sites,heads,anchors,true,strict=True):
        ds = (b.response.index_select(-1,site.idx).float()-a.response.float()).bfloat16().float()
        y = b.write.float()-a.write.float()
        pred = F.linear(ds,head.weights.float())
        def project(x):
            return decode(encode(x,site.v_analysis),site.v.float())
        def energy(x):
            return float(x.square().sum())
        e = y-pred
        py,pe = project(y),project(e)
        inside,outside,total = energy(pe),energy(e-pe),energy(e)
        motion = energy(y)
        rounderr = abs(inside+outside-total)/max(motion,1e-12)
        if rounderr>5e-5:
            raise ValueError(f"Orthogonal error identity changed: {rounderr}")
        response = b.response.index_select(-1,site.idx)
        stages.append(dict(motion=motion,inside_motion=energy(py),outside_motion=energy(y-py),inside_error=inside,
                           outside_error=outside,total_error=total,decomposition_relative=rounderr,
                           replay_error=energy(head(response,a,1.).float()-b.write.float()),
                           original_columns_error=energy(head(response,a,0.).float()-b.write.float())))
    return stages


@torch.inference_mode()
def main(args):
    start = perf_counter()
    fit = json.loads(args.fit.read_text())
    original = read(args.reference.parent/"eval.jsonl")
    if (digest(args.dense)!=fit["dense_sha"] or digest(args.reference)!=original[-1]["sha"]
            or original[0]["gain"]!=1. or any(fit["hashes"][str(p)]!=digest(p) for p in (args.weights,args.protocol,args.capture))):
        raise ValueError("Changed control, source channels, coefficients or registered strength")
    ref = dict(np.load(args.reference,allow_pickle=False))
    banks = torch.load(args.weights,map_location="cpu",weights_only=True)
    dense = torch.load(args.dense,map_location="cpu",weights_only=True)
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    quant = FourBit(model)
    frames = []
    records = [r for r in read(args.capture)[1:-1] if r["domain"]!="fit"]
    with (args.out/"full-width-eval.jsonl").open("x",buffering=1) as log,quant.apply(),ExitStack() as stack:
        def emit(**r):
            log.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        net = SampledCore(model,banks)
        if net.hashes()!=original[0]["compiled"]:
            raise ValueError("The input projection or original narrow output bank changed")
        heads = []
        for site,ds,(_,out),expected in zip(net.sites,dense,modules(model),fit["metrics"],strict=True):
            head = FullWrite(ds.to("musa"),out.weight.index_select(1,site.idx).contiguous())
            if fingerprint(head.weights)!=expected["sha"] or fingerprint(head.prior)!=expected["prior_sha"]:
                raise ValueError("Compiled output maps differ from the fitted ones")
            heads.append(head)
            stack.enter_context(patch.object(site,"complete",head))
        files = [args.capture,args.protocol,args.fit,args.weights,args.reference,Path(__file__),
                 *[Path(__file__).with_name(f) for f in ("sampled_core.py","sampled_core_replay.py","sampled_core_eval.py")]]
        emit(kind="setup",revision=fit["revision"],gain=1.,dense_sha=fit["dense_sha"],hashes={str(p):digest(p) for p in files})
        for rec in records:
            domain,i,n = rec["domain"],rec["i"],rec["positions"]
            d = sample_doc(args.scratch,rec,("y6","y8","bf8","label"))
            freq = model.freqs_cis[:,:n]
            ref_lp = model.lm_head(d["bf8"][0]).float().log_softmax(-1)
            milestones = {t:model.lm_head(d[f"y{t}"][0]).float().log_softmax(-1) for t in (6,8)}
            ix = (ref["domain"]==domain)&(ref["document"]==i)
            row = {k:ref[k][ix] for k in ("domain","document","position","target","teacher","challenger")}
            y,lab = ref_lp.argmax(-1),d["label"][0]
            np.testing.assert_array_equal(y.cpu().numpy(),row["teacher"])
            np.testing.assert_array_equal(lab.cpu().numpy(),row["target"])
            shallow = scores(model,d["h5"],freq)
            shallow.scatter_(1,y[:,None],-torch.inf)
            rival = shallow.argmax(-1)
            np.testing.assert_array_equal(rival.cpu().numpy(),row["challenger"])
            at = torch.arange(n,device="musa")
            def measure(arm,h,t):
                logits = scores(model,h,freq)
                lp = logits.log_softmax(-1)
                row[arm+"__top"] = logits.argmax(-1).cpu().numpy().astype(np.int32)
                row[arm+"__kl"] = token_kl(ref_lp,lp).cpu().numpy()
                row[arm+"__target_kl"] = token_kl(milestones[t],lp).cpu().numpy()
                row[arm+"__nll"] = (-lp[at,lab]).cpu().numpy()
                row[arm+"__margin"] = (logits[at,y]-logits[at,rival]).cpu().numpy()
                row[arm+"__state_mse"] = (h.float()-d[f"h{t}"].float()).square().mean(-1)[0].cpu().numpy()
            for t in (5,6,8):
                label = f"native{t}"
                measure(label,d[f"h{t}"],6 if t==6 else 8)
                for suffix in ("top","kl","nll","target_kl","margin","state_mse"):
                    k = label+"__"+suffix
                    np.testing.assert_array_equal(row[k],ref[k][ix])
            anchors = net.anchors(teacher(model,d,5,freq))
            true = {t:teacher(model,d,t,freq) for t in (6,7,8)}
            audit = None
            for arm,mode in (("wide","joint"),("wide_rows","rows"),("wide_columns","columns"),("wide_true_samples","true_samples")):
                states = net.run(d["h5"],d["e"],freq,anchors,1.,mode,true)
                for t in (6,8):
                    measure(arm+str(t),states[t],t)
                if mode=="joint" and i==0:
                    audit = independent(net,model,d,freq,anchors,true[6],1.,states[8])
            stage = {t:geometry(net,heads,anchors,true[t]) for t in (6,7,8)}
            if any(not np.isfinite(v).all() for v in row.values() if v.dtype.kind=="f"):
                raise ValueError("Nonfinite measured output")
            frames.append(row)
            emit(kind="document",domain=domain,i=i,token_sha=rec["token_sha"],positions=n,stage=stage,checks=audit)
            if torch.musa.max_memory_allocated()>30*2**30 or perf_counter()-start>85:
                raise RuntimeError("Additional evaluation exceeded the registered limit")
        if sum(len(r["teacher"]) for r in frames)!=4352:
            raise ValueError("Incomplete evaluation")
        dest = args.out/"full-width-positions.npz"
        with dest.open("xb") as f:
            np.savez_compressed(f,**{k:np.concatenate([r[k] for r in frames]) for k in frames[0]})
        sync("musa")
        emit(kind="complete",positions=4352,sha=digest(dest),seconds=perf_counter()-start,peak_bytes=torch.musa.max_memory_allocated())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","scratch","protocol","fit","weights","dense","reference","out"):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
