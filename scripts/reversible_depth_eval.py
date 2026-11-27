"""Replay closed horizon operators on held-out causal prefixes and audit their own Coda history."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from antithetic_loop_capture import head_input
from decode import ContiguousKV
from future_step_fit import token_kl
from future_step_model import GROUP, HEADS, document
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from reversible_depth import DepthCoordinates, act


def relative(x, ref):
    return float((x.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-10))


def cache_check(model, net, data, mat):
    n = 9
    short = [data[k][:,:n] for k in ("e","h4","h5")]
    joint = net.predict(net.anchors(*short),mat)
    state = torch.cat([net.predict(net.anchors(*(v[:,t:t+1] for v in short)),mat) for t in range(n)],dim=1)
    result = dict(single_vs_prefix_state=relative(state,joint))
    for label,h,full in (("fold",state,joint),("native5",short[-1],short[-1])):
        cache = ContiguousKV(n)
        lp = []
        for t in range(n):
            cache.begin(1)
            pos = torch.tensor([t],device="musa")
            logits = model.predict_from_latents(h[:,t:t+1],cache_position=pos,past_key_values=cache).logits
            lp.append(logits[0].float().log_softmax(-1))
        incremental = torch.cat(lp)
        expected = model.lm_head(head_input(model,full,model.freqs_cis[:,:n])[0]).float().log_softmax(-1)
        if set(cache.tensors)!=set(range(-len(model.transformer.coda),0)):
            raise ValueError("Unexpected late Core allocation")
        result[label] = dict(kl=float(token_kl(expected,incremental).mean()),top=int((expected.argmax(-1)==incremental.argmax(-1)).sum()),
                             positions=n,cache_layers=sorted(cache.tensors),cache_bytes=cache.bytes())
    return result


def algebra_check(net, data, anchors, composite):
    ctx, z5, delta = anchors
    roundtrip = max(relative(net.decode(net.encode(data[key],ctx),ctx),data[key]) for key in ("h4","h5"))
    z = z5[0,:3].cpu().double().numpy().reshape(-1,HEADS,GROUP)
    v = delta[0,:3].cpu().double().numpy().reshape(z.shape)
    a = net.operator[0].bfloat16().cpu().double().numpy()
    mat = composite.cpu().double().numpy()
    def product(x,w):
        return np.einsum("ngi,gij->ngj",x,w)
    bias = z-product(z-v,a)
    literal = z
    for _ in range(3):
        literal = product(literal,a)+bias
    displacement = literal-z
    den = max(np.linalg.norm(displacement),1e-12)
    exact = product(v,a+a@a+a@a@a)
    closed = act(delta[:,:3],composite).cpu().double().numpy().reshape(v.shape)
    result = dict(roundtrip=roundtrip,anchor_zero=relative(net.decode(z5,ctx),data["h5"]),
                  exact_polynomial_relative=float(np.linalg.norm(exact-displacement)/den),
                  bf16_coeff_relative=float(np.linalg.norm(product(v,mat)-displacement)/den),
                  deployed_relative=float(np.linalg.norm(closed-displacement)/den))
    if roundtrip>.005 or result["exact_polynomial_relative"]>1e-8 or result["deployed_relative"]>.025:
        raise ValueError(f"Fold failed its algebraic identity: {result}")
    return result


@torch.inference_mode()
def main(args):
    start = perf_counter()
    fit,cap = read(args.fit),read(args.capture)
    chosen = {r["arm"]:r for r in fit if r["kind"]=="selected"}
    if (fit[-1]["kind"]!="complete" or set(chosen)!={"fold","direct"}
            or any(fit[0]["hashes"][str(p)]!=digest(p) for p in (args.capture,args.protocol))):
        raise ValueError("Unverified training or selection")
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    nets,mat = {},{}
    for name in ("ridge","fold","direct"):
        path = args.weights/(name+".pt")
        if digest(path)!=(fit[0]["ridge_sha"] if name=="ridge" else chosen[name]["sha"]):
            raise ValueError("Changed checkpoint")
        net = DepthCoordinates(name,fit[0]["calibration"]["scale"]).to("musa")
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        nets[name] = net
        mat[name] = {k:net.matrix(k) for k in (1,2,3)}
    ref = np.load(args.reference,allow_pickle=False)
    rows = []
    with (args.out/"eval.jsonl").open("x",buffering=1) as log:
        def emit(**r):
            log.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=cap[0]["revision"],hashes={str(p):digest(p) for p in
             (args.capture,args.fit,args.protocol,args.reference,Path(__file__),Path(__file__).with_name("reversible_depth.py"))})
        for r in cap[1:-1]:
            if r["domain"]=="fit":
                continue
            fields = ("e","h4","h5","h6","h7","h8","bf8","y6","y7","y8","label")
            data = {k:v.unsqueeze(0).to("musa") for k,v in document(args.scratch,r,fields).items()}
            n,domain = r["positions"],r["domain"]
            freq = model.freqs_cis[:,:n]
            lab = data["label"][0]
            teacher = model.lm_head(data["bf8"][0]).float().log_softmax(-1)
            targets = {t:model.lm_head(data[f"y{t}"][0]).float().log_softmax(-1) for t in (6,7,8)}
            row = dict(domain=np.full(n,domain),document=np.full(n,r["i"],np.int16),position=np.arange(n,dtype=np.int16),
                       teacher=teacher.argmax(-1).cpu().numpy().astype(np.int32),target=lab.cpu().numpy().astype(np.int32))
            def score(name,h,t):
                lp = model.lm_head(head_input(model,h,freq)[0]).float().log_softmax(-1)
                row[name+"__top"] = lp.argmax(-1).cpu().numpy().astype(np.int32)
                row[name+"__kl"] = token_kl(teacher,lp).cpu().numpy()
                row[name+"__target_kl"] = token_kl(targets[t],lp).cpu().numpy()
                row[name+"__nll"] = -lp.gather(-1,lab[:,None])[:,0].cpu().numpy()
                row[name+"__state_mse"] = (h.float()-data[f"h{t}"].float()).square().mean(-1)[0].cpu().numpy()
                if name=="native5":
                    for target,q in targets.items():
                        row[f"anchor_kl{target}"] = token_kl(q,lp).cpu().numpy()
                        row[f"anchor_mse{target}"] = (h.float()-data[f"h{target}"].float()).square().mean(-1)[0].cpu().numpy()
            for t in range(4,9):
                score(f"native{t}",data[f"h{t}"],t if t>=6 else 8)
            e, h4, h5 = [data[key] for key in ("e","h4","h5")]
            score("constant8",(h5.float()+3*(h5.float()-h4.float())).bfloat16(),8)
            audit = {}
            for name,net in nets.items():
                anchors = net.anchors(e,h4,h5)
                for k in (1,2,3):
                    score(name+str(5+k),net.predict(anchors,mat[name][k]),5+k)
                if name in ("fold","ridge"):
                    context,z5,delta = anchors
                    for t in (6,7,8):
                        z = net.encode(data[f"h{t}"],context)
                        move = z-z5
                        forecast = act(delta,mat[name][t-5])
                        row[f"{name}_latent_error{t}"] = (forecast-move).square().mean(-1)[0].cpu().numpy()
                        row[f"{name}_latent_motion{t}"] = move.square().mean(-1)[0].cpu().numpy()
                if name!="ridge":
                    fresh = net.anchors(e,h5,data["h6"])
                    score(name+"_reanchor8",net.predict(fresh,mat[name][2]),8)
                if name=="fold":
                    score("fold_shift8",net.predict(anchors,mat[name][3],donor=True),8)
                    if r["i"]==0:
                        audit["algebra"] = algebra_check(net,data,anchors,mat[name][3])
                        audit["cache"] = cache_check(model,net,data,mat[name][3])
                        sliced = [v[:,:9] for v in (e,h4,h5)]
                        audit["truncated_prefix"] = relative(net.predict(net.anchors(*sliced),mat[name][3]),
                                                              net.predict(anchors,mat[name][3])[:,:9])
            mask = (ref["domain"]==domain)&(ref["document"]==r["i"])
            at = ref["position"][mask]
            err = 0.
            for t in (4,5,6,8):
                np.testing.assert_array_equal(row[f"native{t}__top"][at],ref[f"U_unit_{t}__top"][mask])
                for field in ("nll","kl"):
                    err = max(err,float(np.abs(row[f"native{t}__{field}"][at]-ref[f"U_unit_{t}__{field}"][mask]).max()))
            if err>2e-5 or any(not np.isfinite(v).all() for v in row.values() if v.dtype.kind=="f"):
                raise ValueError("Reference or finite-score audit failed")
            rows.append(row)
            peak = torch.musa.max_memory_allocated()
            if peak>25*2**30 or perf_counter()-start>100:
                raise RuntimeError("Held replay exceeded resource cap")
            emit(kind="document",domain=domain,i=r["i"],positions=n,checks=audit,reference_error=err,token_sha=r["token_sha"])
        path = args.out/"positions.npz"
        with path.open("xb") as out:
            np.savez_compressed(out,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
        total = sum(len(r["position"]) for r in rows)
        if total!=4352:
            raise ValueError("Incomplete evaluation")
        sync("musa")
        emit(kind="complete",positions=total,seconds=perf_counter()-start,peak_bytes=peak,rows_sha=digest(path))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","fit","reference","protocol","scratch","weights","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
