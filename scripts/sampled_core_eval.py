"""Evaluate live compact-KV trajectories and provide true measurements or true writes as controls."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from candidate_margins import FourBit
from decode import ContiguousKV
from future_step_fit import token_kl
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from residual_transport import scores
from sampled_core import Branch, decode, encode, modules, sample_doc, teacher
from sampled_core_replay import SampledCore


MODES = ("joint","columns","rows","attention","ffn","true_samples","true_projected","true_writes")


def relative(x,y):
    return float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-12))


def select(net,model,records,scratch):
    totals = np.zeros(3)
    docs = []
    if len(records)!=12:
        raise ValueError("Incorrect choice split")
    for rec in records:
        d = sample_doc(scratch,rec,("y8",))
        freq = model.freqs_cis[:,:rec["positions"]]
        anchor = net.anchors(teacher(model,d,5,freq))
        truth = model.lm_head(d["y8"][0]).float().log_softmax(-1)
        losses = []
        for s in (0.,.5,1.):
            states = net.run(d["h5"],d["e"],freq,anchor,s,"joint")
            p = scores(model,states[8],freq).log_softmax(-1)
            losses.append(float(token_kl(truth,p).sum()))
        totals += losses
        docs.append(dict(i=rec["i"],token_sha=rec["token_sha"],sums=losses))
    return (0.,.5,1.)[int(totals.argmin())],(totals/768).tolist(),docs


def independent(net,model,data,freq,anchor,truth,gain,joint):
    n = 9
    cache = ContiguousKV(n)
    states,logits = [],[]
    for j in range(n):
        sl = slice(j,j+1)
        small = [Branch(a.x[:,sl],a.pre[:,sl],a.response[:,sl],a.write[:,sl]) for a in anchor]
        cache.begin(1)
        h = net.run(data["h5"][:,sl],data["e"][:,sl],freq[:,sl],small,gain,"joint",cache=cache)[8]
        states.append(h)
        logits.append(model.predict_from_latents(h,cache_position=torch.tensor([j],device="musa"),past_key_values=cache).logits[0])
    direct = scores(model,joint,freq)[:n].log_softmax(-1)
    cached = torch.cat(logits).log_softmax(-1)
    layers = sorted(cache.tensors)
    if layers!=[-2,-1]+list(range(22,34)) or cache.bytes()!=n*(36864+42240):
        raise ValueError("Different incremental KV allocation")
    selected = []
    for i,(site,base,b,(_,out)) in enumerate(zip(net.sites,anchor,truth,modules(model),strict=True)):
        # Materialize the full-width input change and scaled native output columns independently.
        delta = (b.x[:,:3].float()-base.x[:,:3].float()).bfloat16()
        code = encode(delta,site.u_analysis)
        native_u = site.original_basis
        dx = decode(code.float(),native_u.float())
        expected = F.linear(dx,site.full_rows.float())
        made = F.linear(code,site.input_map)
        ds = (b.response[:,:3].index_select(-1,site.idx).float()-base.response[:,:3].float()).bfloat16()
        outs = F.linear(ds.float(),out.weight.index_select(1,site.idx).float())
        z = encode(outs,site.v_analysis)
        made_z = F.linear(ds,site.native_map)
        selected.append(dict(input=relative(made,expected),output=relative(made_z,z)))
    check = net.run(data["h4"],data["e"],freq,anchor,gain,"joint")[6]
    if max(max(v.values()) for v in selected)>.03:
        raise ValueError("Compiled map differs from explicit lifted native rows or columns")
    return dict(positions=n,layers=layers,bytes=cache.bytes(),late_heads=cache.tensors[22][0].shape[1],
                state_relative=relative(torch.cat(states,1),joint[:,:n]),kl=float(token_kl(direct,cached).mean()),
                greedy_matches=int((direct.argmax(-1)==cached.argmax(-1)).sum()),maps=selected,
                zero_change_state_relative=relative(check,data["h5"]))


@torch.inference_mode()
def main(args):
    start = perf_counter()
    fit,cap = json.loads(args.fit.read_text()),read(args.capture)
    if (fit["weights_sha"]!=digest(args.weights) or any(fit["hashes"][str(p)]!=digest(p) for p in (args.capture,args.protocol))
            or next(v for k,v in fit["hashes"].items() if k.endswith("/sampled_core.py"))!=digest(Path(__file__).with_name("sampled_core.py"))):
        raise ValueError("Unverified calibration")
    old = dict(np.load(args.reference,allow_pickle=False))
    if read(args.reference.parent/"eval.jsonl")[-1]["rows_sha"]!=digest(args.reference):
        raise ValueError("Changed ordinary references")
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    quant = FourBit(model)
    records = [r for r in cap[1:-1] if r["domain"]!="fit"]
    weights = torch.load(args.weights,map_location="cpu",weights_only=True)
    frames = []
    with (args.out/"eval.jsonl").open("x",buffering=1) as log,quant.apply():
        def emit(**r):
            log.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        net = SampledCore(model,weights)
        gain,valid,choice = select(net,model,[r for r in records if r["domain"]=="validation"],args.scratch)
        files = (args.capture,args.protocol,args.weights,args.fit,args.reference,Path(__file__),
                 Path(__file__).with_name("sampled_core.py"),Path(__file__).with_name("sampled_core_replay.py"))
        emit(kind="setup",revision=fit["revision"],gain=gain,valid=valid,validation_docs=choice,
             compiled=net.hashes(),hashes={str(p):digest(p) for p in files})
        for rec in records:
            domain,i,n = rec["domain"],rec["i"],rec["positions"]
            d = sample_doc(args.scratch,rec,("y6","y8","bf8","label"))
            freq = model.freqs_cis[:,:n]
            reference = model.lm_head(d["bf8"][0]).float().log_softmax(-1)
            milestones = {t:model.lm_head(d[f"y{t}"][0]).float().log_softmax(-1) for t in (6,8)}
            y,lab = reference.argmax(-1),d["label"][0]
            shallow_scores = scores(model,d["h5"],freq)
            shallow_scores.scatter_(1,y[:,None],-torch.inf)
            challenger = shallow_scores.argmax(-1)
            row = dict(domain=np.full(n,domain),document=np.full(n,i,np.int16),position=np.arange(n,dtype=np.int16),
                       target=lab.cpu().numpy().astype(np.int32),teacher=y.cpu().numpy().astype(np.int32),
                       challenger=challenger.cpu().numpy().astype(np.int32))
            at = torch.arange(n,device="musa")
            def measure(label,h,t):
                logits = scores(model,h,freq)
                lp = logits.log_softmax(-1)
                row[label+"__top"] = logits.argmax(-1).cpu().numpy().astype(np.int32)
                row[label+"__kl"] = token_kl(reference,lp).cpu().numpy()
                row[label+"__target_kl"] = token_kl(milestones[t],lp).cpu().numpy()
                row[label+"__nll"] = (-lp[at,lab]).cpu().numpy()
                row[label+"__margin"] = (logits[at,y]-logits[at,challenger]).cpu().numpy()
                row[label+"__state_mse"] = (h.float()-d[f"h{t}"].float()).square().mean(-1)[0].cpu().numpy()
            anchors = net.anchors(teacher(model,d,5,freq))
            truth = {t:teacher(model,d,t,freq) for t in (6,7,8)}
            for t in (5,6,8):
                measure(f"native{t}",d[f"h{t}"],6 if t==6 else 8)
            audit = None
            for mode in MODES:
                outcome = net.run(d["h5"],d["e"],freq,anchors,gain,mode,truth)
                for t in (6,8):
                    measure(mode+str(t),outcome[t],t)
                if mode=="joint" and i==0:
                    audit = independent(net,model,d,freq,anchors,truth[6],gain,outcome[8])
                if mode=="true_writes" and any(not torch.equal(outcome[t],d[f"h{t}"]) for t in (6,7,8)):
                    raise ValueError("Supplying all native writes changed the full trajectory")
            stage = {t:net.quality_at_true_inputs(anchors,truth[t],gain) for t in (6,7,8)}
            ix = (old["domain"]==domain)&(old["document"]==i)
            err = 0.
            np.testing.assert_array_equal(row["teacher"],old["teacher"][ix])
            for t in (5,6,8):
                a = f"native{t}"
                np.testing.assert_array_equal(row[a+"__top"],old[a+"__top"][ix])
                for m in ("kl","nll"):
                    err = max(err,float(np.abs(row[a+"__"+m]-old[a+"__"+m][ix]).max()))
            if err>2e-5 or any(not np.isfinite(v).all() for v in row.values() if v.dtype.kind=="f"):
                raise ValueError("Reference or finite-output check failed")
            frames.append(row)
            peak = torch.musa.max_memory_allocated()
            emit(kind="document",domain=domain,i=i,token_sha=rec["token_sha"],positions=n,stage=stage,checks=audit,
                 reference_error=err,elapsed=perf_counter()-start)
            if peak>30*2**30 or perf_counter()-start>145:
                raise RuntimeError("Held evaluation exceeded its resource budget")
        dest = args.out/"positions.npz"
        if sum(len(r["teacher"]) for r in frames)!=4352:
            raise ValueError("Incomplete evaluation coverage")
        with dest.open("xb") as f:
            np.savez_compressed(f,**{k:np.concatenate([r[k] for r in frames]) for k in frames[0]})
        sync("musa")
        emit(kind="complete",positions=4352,sha=digest(dest),seconds=perf_counter()-start,peak_bytes=peak)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","scratch","protocol","fit","weights","reference","out"):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
