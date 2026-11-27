"""Measure how many natural late corrections survive an observed or a full local Jacobian."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import transformers
from torch.nn import functional as F

from anchor_jacobian import LocalCore, folded_direction, relative
from antithetic_loop_capture import head_input
from causal_control import REV
from future_step_model import document
from huginn_runtime import initial, step, sync
from logit_direction import digest, read
from merged_frontier import WEIGHTS
from quantized_membership_capture import selected_metrics
from value_transfer import fixed_model


def independent(core, h, e, freq, direction):
    def math_attention(q,k,v,*args,**kwargs):
        if not kwargs.get("is_causal") or kwargs.get("dropout_p",0.):
            raise ValueError("Unexpected smooth attention call")
        n = q.shape[-2]
        mask = torch.ones(n,n,device=q.device,dtype=torch.bool).triu(1)
        scores = q @ k.transpose(-1,-2) / q.shape[-1]**.5
        return scores.masked_fill(mask,-torch.inf).softmax(-1) @ v

    def forward(x):
        with patch.object(F,"scaled_dot_product_attention",math_attention):
            out = core.adapter(torch.cat((x,e),dim=-1))
            for i,block in enumerate(core.blocks):
                out = block(out,freq,torch.tensor(i),None,None)
        return out

    primal, _, tape = core.at(h,e,freq,save=True)
    jv = core.apply(tape,direction,freq)
    with torch.enable_grad():
        x = h.detach().requires_grad_(True)
        reference = forward(x)
        grad = torch.autograd.grad(reference,x,grad_outputs=jv.detach())[0]
    lhs = float(jv.cpu().double().square().sum())
    rhs = float((grad.cpu().double()*direction.cpu().double()).sum())
    transpose_error = abs(lhs-rhs)/max(lhs,1e-12)
    differences = []
    for eps in (.02,.01):
        numerical = (forward(h+eps*direction)-forward(h-eps*direction))/(2*eps)
        differences.append(relative(numerical-jv,jv))
    later = direction.clone()
    later[:,:5].zero_()
    leak = float(core.apply(tape,later,freq)[:,:5].abs().max())
    primal_error = relative(reference.detach()-primal,primal)
    if primal_error>1e-4 or transpose_error>.002 or differences[-1]>.025 or leak>1e-7:
        raise ValueError(f"Independent derivative check failed: {primal_error,transpose_error,differences,leak}")
    return dict(primal_relative=primal_error,adjoint_relative=transpose_error,central_relative=differences,
                future_leak=leak,positions=h.shape[1])


def row_norm(x):
    return x.float().norm(dim=-1)


def row_relative(error,reference):
    return row_norm(error)/row_norm(reference).clamp_min(1e-12)


def measure_document(model, smooth, joint, record, rec, gains, sign):
    e, target = record["e"][None],record["label"]
    n = e.shape[1]
    freq = model.freqs_cis[:,:n]
    h = initial(model,e,rec["seed"])
    teacher = model.lm_head(record["bf8"]).float().log_softmax(-1)
    prediction = {}
    def score(name, state):
        features = head_input(model,state.to(e.dtype),freq)[0]
        metrics = selected_metrics(model.lm_head(features).float(),teacher,target)
        prediction.update({name+"__"+k:v for k,v in metrics.items()})

    states = {}
    for depth in range(1,9):
        emb = e*gains[depth-1] if depth<=4 else e
        h = step(model,h,emb,freq,depth)
        if depth>=3:
            states[depth] = h
        if depth>=4:
            score("native"+str(depth),h)
    h3,h4,h5,h6,h7,h8 = (states[k].float() for k in range(3,9))
    d, s = h5-h4,h4-h3
    sampled = rec["i"]==0
    checks = dict()
    if sampled:
        checks["independent"] = independent(smooth,h4[:,:9],e[:,:9].float(),freq[:,:9],d[:,:9])
    _, _, tape = smooth.at(h4,e.float(),freq,save=True)
    # The observed point and the affine intercept match the deployed precision.
    # All true later states below are confined to diagnostics and references.
    js,jd,j6,j7 = smooth.apply(tape,torch.cat((s,d,h6-h4,h7-h4)),freq).chunk(4)
    defect6,defect7,defect8 = h6-h5-jd,h7-h5-j6,h8-h5-j7
    old6_direction = j6-jd
    jjd,jdefect6,jjold6 = smooth.apply(tape,torch.cat((jd,defect6,old6_direction)),freq).chunk(3)
    jjjd,earlier_error = smooth.apply(tape,torch.cat((jjd,jdefect6+defect7)),freq).chunk(2)
    frozen6, frozen7 = h5+jd,h5+jd+jjd
    frozen8 = frozen7+jjjd
    checks["defect_identity"] = relative((h8-frozen8)-(earlier_error+defect8),h8-frozen8)
    if checks["defect_identity"]>.002:
        raise ValueError(f"Accumulated remainder identity failed: {checks['defect_identity']}")
    score("frozen6",frozen6)
    score("frozen7",frozen7)
    score("frozen8",frozen8)
    score("true_input8",h5+j7)
    score("last_refresh8",step(model,frozen7.to(e.dtype),e,freq,8))
    score("recenter_old8",h6+old6_direction+jjold6)
    del tape
    _, _, next_tape = smooth.at(h5,e.float(),freq,save=True)
    moving = smooth.apply(next_tape,h6-h5,freq)
    score("recenter_fresh8",h6+moving+smooth.apply(next_tape,moving,freq))
    del next_tape

    diagnostics = dict(defect6=row_relative(defect6,h6-h5),defect7=row_relative(defect7,h7-h6),
                       defect8=row_relative(defect8,h8-h7),frozen8_error=row_relative(h8-frozen8,h8-h4),
                       transferred_early=row_relative(earlier_error,h8-frozen8),
                       local_final=row_relative(defect8,h8-frozen8),
                       displacement_alignment=(s*d).sum(-1).square()/
                       (s.square().sum(-1)*d.square().sum(-1)).clamp_min(1e-12))
    hv = states[4]
    anchor, y, _ = joint.at(hv,e,freq,s)
    alternate, random_y, _ = joint.at(hv,e,freq,s*sign)
    if not torch.equal(anchor,alternate):
        raise ValueError("Matched probes altered the primal relative to each other")
    score("joint5",anchor)
    checks["joint_primal_vs_native"] = relative(anchor.float()-h5,h5)
    checks["joint_jv_vs_smooth"] = relative(y-js,js)
    checks["closed_vs_loop"] = {}
    for name,direction,response in (("lane8",s,y),("sign8",s*sign,random_y),("secant8",s,d)):
        endpoint, error, increment = folded_direction(h4,anchor if name!="secant8" else h5,direction,response)
        if error>2e-5:
            raise ValueError(f"Rank-one power mismatch: {name}/{error}")
        checks["closed_vs_loop"][name] = error
        score(name,endpoint)
        if name=="lane8":
            diagnostics["one_lane_jd_error"] = row_relative(jd-increment,jd)
    packed = {k:v[0].cpu().numpy() for k,v in diagnostics.items()}
    return dict(domain=np.full(n,rec["domain"]),document=np.full(n,rec["i"]),position=np.arange(n),
                target=target.cpu().numpy().astype(np.int32),teacher=teacher.argmax(-1).cpu().numpy().astype(np.int32),
                **prediction,**packed), checks


@torch.no_grad()
def main(args):
    started = perf_counter()
    torch.set_float32_matmul_precision("highest")
    capture = read(args.capture)
    previous = read(args.previous)
    if (capture[0]["revision"]!=REV or capture[0]["merged_sha"]!=WEIGHTS
            or capture[-1]["positions"]!=12032 or previous[-1]["rows_sha"]!=digest(args.reference)):
        raise ValueError("Wrong model or trajectory panel")
    ref = dict(np.load(args.reference,allow_pickle=False))
    if len(set(zip(ref["domain"],ref["document"],ref["position"],strict=True)))!=len(ref["target"]):
        raise ValueError("Duplicate reference positions")
    args.out.mkdir(parents=True,exist_ok=True)
    rows = []
    with fixed_model(args) as model, (args.out/"capture.jsonl").open("x",buffering=1) as log:
        def emit(**row):
            log.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        if model.transformer.adapter.bias is not None or model.config.test_time_noise!=0:
            raise ValueError("The pinned deterministic, bias-free Core is required")
        smooth, joint = LocalCore(model,True),LocalCore(model,False)
        sign_np = np.random.default_rng(201527).choice((-1.,1.),size=model.config.n_embd).astype(np.float32)
        sign = torch.from_numpy(sign_np).to("musa")
        paths = (args.capture,args.previous,args.reference,args.protocol,Path(__file__),Path(__file__).with_name("anchor_jacobian.py"))
        emit(kind="setup",revision=REV,merged_sha=WEIGHTS,**{k:capture[0][k] for k in
             ("wiki_revision","train_sha","test_sha","pg_sha","gains")},sign_seed=201527,card=torch.musa.get_device_name(),
             torch=str(torch.__version__),transformers=transformers.__version__,hashes={str(p):digest(p) for p in paths})
        for rec in capture[1:-1]:
            d,i = rec["domain"],rec["i"]
            if d not in ("wiki_test","pg19"):
                continue
            raw = document(args.scratch,rec,("e","bf8","label"))
            inputs = {k:v.to("musa") for k,v in raw.items()}
            row, checks = measure_document(model,smooth,joint,inputs,rec,capture[0]["gains"],sign)
            subset = (ref["domain"]==d)&(ref["document"]==i)
            keep = ref["position"][subset]
            for field in ("teacher","target"):
                np.testing.assert_array_equal(row[field][keep],ref[field][subset])
            reference_error = 0.
            for depth in (4,5,6,8):
                for field in ("top","kl","nll"):
                    left = row[f"native{depth}__{field}"][keep]
                    right = ref[f"M_phase_{depth}__{field}"][subset]
                    if field=="top":
                        np.testing.assert_array_equal(left,right)
                    else:
                        reference_error=max(reference_error,float(np.abs(left-right).max()))
            if reference_error>2e-5 or not all(np.isfinite(v).all() for v in row.values() if v.dtype.kind=="f"):
                raise ValueError("Nonfinite scores or changed natural reference")
            peak = torch.musa.max_memory_allocated()
            if peak>36*2**30:
                raise MemoryError(f"Registered memory cap exceeded: {peak}")
            rows.append(row)
            emit(kind="document",domain=d,i=i,positions=len(row["target"]),reference_positions=len(keep),
                 token_sha=rec["token_sha"],seed=rec["seed"],reference_error=reference_error,checks=checks,
                 elapsed=perf_counter()-started,peak_bytes=peak)
        path = args.out/"positions.npz"
        with path.open("xb") as f:
            np.savez_compressed(f,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
        sync("musa")
        emit(kind="complete",rows_sha=digest(path),documents=len(rows),seconds=perf_counter()-started,
             peak_bytes=torch.musa.max_memory_allocated())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","checkpoint","capture","scratch","previous","reference","protocol","out"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
