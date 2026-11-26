"""Forecast a past token's next-loop value coordinates from its completed shallower endpoint."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from block_evidence import captured_step, replay
from candidate_margins import documents
from causal_control import REV
from distributed_refresh import arm_result, records, verify_arm
from gate_curvature import ordered_candidates
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from return_head import coda


RANK = 32


@dataclass
class Basis:
    encoder: torch.Tensor
    analyze: torch.Tensor
    decoder: torch.Tensor


def fit_bases(attn, targets=("output", "plain")):
    d = attn.head_dim
    heads = attn.n_head
    if (d, heads, attn.chunks) != (96, 55, [5280, 5280, 5280]):
        raise ValueError("unpriced projection shape")
    val = attn.Wqkv.weight[2 * heads*d:].float().reshape(heads, d, -1)
    out = attn.proj.weight.float().reshape(-1, heads, d).permute(1, 2, 0)
    covariance = (val @ val.transpose(1, 2)).cpu().double().numpy()
    gram = (out @ out.transpose(1, 2)).cpu().double().numpy()
    modes, checks = {}, {}
    for name in targets:
        metric = np.linalg.cholesky(gram).transpose(0, 2, 1) if name == "output" else np.broadcast_to(np.eye(d), gram.shape)
        target = metric @ covariance @ metric.transpose(0, 2, 1)
        eig, axes = np.linalg.eigh(target)
        axes = axes[:, :, -RANK:]
        analyze = axes.transpose(0, 2, 1) @ metric
        decoder = np.linalg.solve(metric, axes)
        residual = np.max(np.abs(analyze @ decoder - np.eye(RANK)))
        if residual > 1e-8 or np.min(eig) < -1e-5:
            raise ValueError("invalid weighted projection")
        def tensor(x):
            return torch.from_numpy(np.ascontiguousarray(x)).float().to(val.device)
        analysis = tensor(analyze)
        packed = (analysis @ val).flatten(0, 1).to(attn.Wqkv.weight.dtype)
        modes[name] = Basis(packed, analysis, tensor(decoder).to(packed.dtype))
        checks[name] = dict(duality_error=float(residual),
                            retained_isotropic_energy=(eig[:, -RANK:].sum(1) / eig.sum(1)).tolist())
    return modes, checks


def native_bank(model, cpu, seed, device):
    pos = torch.arange(len(cpu) - 1, device=device)
    freq = model.freqs_cis.index_select(1, pos)
    e, _ = model.embed_inputs(cpu[None, :-1].to(device), position_ids=pos)
    h = initial(model, e, seed)
    hidden, kv, logits = {0: h}, {}, {}
    for depth in range(1, 9):
        if depth == 5:
            h, fifth, _, fifth_inputs, _ = records(model, h, e, freq, depth)
            kv[depth] = fifth.kv
        elif depth <= 6:
            h, trace = captured_step(model, h, e, freq, depth)
            kv[depth] = trace.kv
        else:
            h = step(model, h, e, freq, depth)
        if depth in (4, 5, 6, 8):
            hidden[depth] = h
            logits[depth] = coda(model, h, freq)[0]
    return e, freq, hidden, kv, logits, fifth, fifth_inputs


@dataclass
class History:
    key: torch.Tensor
    value: torch.Tensor
    code: torch.Tensor | None = None
    decoder: torch.Tensor | None = None


def forecast(model, e, h5, kv, fifth, fifth_inputs, bases):
    source = {n: [] for n in ("cap", "true_v", "true_kv", "true_rank", "pred_rank", "plain_rank", "full_replay", "slope")}
    states, geometry = model.transformer.adapter(torch.cat((h5, e), dim=-1)), []
    for i, block in enumerate(model.transformer.core_block):
        norm = block.norm_1(states)
        dx = (norm.float() - fifth_inputs[i].float()).to(norm.dtype)
        k5, v5 = kv[5][i]
        k6, v6 = kv[6][i]
        v4 = kv[4][i][1]
        attn = block.attn
        wv = attn.Wqkv.weight[2 * attn.chunks[0]:]
        replayed = F.linear(norm, wv).unflatten(-1, (attn.n_head, attn.head_dim)).transpose(1, 2)
        source["cap"].append(History(k5, v5))
        source["true_v"].append(History(k5, v6))
        source["true_kv"].append(History(k6, v6))
        source["full_replay"].append(History(k5, replayed))
        slope = v5.float() - v4.float()
        source["slope"].append(History(k5, (v5.float()+slope).to(v5.dtype)))
        actual = v6.float() - v5.float()
        for label, basis in bases[i].items():
            projected = lambda x: x @ basis.analyze.transpose(1, 2)
            oracle = projected(actual)
            code = F.linear(dx, basis.encoder).unflatten(-1, (attn.n_head, RANK)).transpose(1, 2)
            if label == "output":
                source["true_rank"].append(History(k5, v5, oracle.to(v5.dtype), basis.decoder))
            arm = "pred_rank" if label == "output" else "plain_rank"
            source[arm].append(History(k5, v5, code, basis.decoder))
            exact_replay = projected(replayed.float()-v5.float())
            # Separate projection/storage roundoff, state prediction and the known old motion.
            vals = (oracle, code.float()-oracle, projected(slope)-oracle,
                    code.float()-exact_replay, exact_replay, actual, replayed.float()-v6.float())
            geometry.append(dict(layer=i, basis=label, energy=[float(v.square().sum()) for v in vals]))
        states = replay(block, states, fifth.attention[i], fifth.ffn[i])
    return source, geometry


def read_prefix(q, key, value, history, checks, layer):
    length = q.shape[2]
    new_q = q.float()
    score = new_q @ history.key.float().transpose(-1, -2)
    score.diagonal(dim1=-2, dim2=-1).copy_((new_q * key.float()).sum(-1))
    age = torch.arange(length, device=q.device)
    probability = (score * q.shape[-1]**-0.5).masked_fill(age[:,None] < age[None,:], float("-inf")).softmax(-1)
    own_weight = probability.diagonal(dim1=-2, dim2=-1).unsqueeze(-1).clone()
    probability.diagonal(dim1=-2, dim2=-1).zero_()
    result = probability @ history.value.float() + own_weight * value.float()
    if history.code is not None:
        pooled = probability @ history.code.float()
        result += pooled @ history.decoder.float().transpose(1, 2)
    result = result.to(q.dtype)
    if checks is not None:
        for t in (0, min(41, length-1)):
            head = 3 + layer
            keys = history.key[0,head,:t+1].cpu().double().clone()
            vals = history.value[0,head,:t+1].cpu().double().clone()
            if history.code is not None:
                vals += history.code[0,head,:t+1].cpu().double() @ history.decoder[head].cpu().double().T
            keys[-1], vals[-1] = key[0,head,t].cpu().double(), value[0,head,t].cpu().double()
            p = ((keys @ q[0,head,t].cpu().double()) * q.shape[-1]**-0.5).softmax(0)
            expected = p @ vals
            error = float((result[0,head,t].cpu().double()-expected).norm() / expected.norm().clamp_min(1e-8))
            if error > .012:
                raise ValueError(f"materialized prefix disagrees with compact reading at {(layer,t,head,error)}")
            checks.append(error)
    return result


def consume(model, h, e, freq, depth, histories, checks=None):
    calls = 0
    def attend(q,k,v,*args,**kwargs):
        nonlocal calls
        i = calls
        calls += 1
        return read_prefix(q,k,v,histories[i],checks,i)
    with patch.object(F, "scaled_dot_product_attention", attend):
        h = step(model,h,e,freq,depth)
    if calls != 4:
        raise ValueError("missing physical blocks")
    return h


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(6)
    reference, previous = read(args.reference), read(args.previous)
    setup = reference[0]
    if (setup["revision"] != REV or reference[-1]["kind"] != "complete" or previous[-1]["kind"] != "complete"
            or previous[0]["reference_sha256"] != digest(args.reference)
            or setup["wiki_test_sha256"] != digest(args.assets/"test.parquet")
            or setup["pg19_panel_sha256"] != digest(args.books)):
        raise ValueError("changed text or checkpoint")
    docs = {(r["corpus"],r["i"]):r for r in reference if r["kind"]=="document"}
    old = {(r["corpus"],r["i"],r["arm"]):r for r in previous if r["kind"]=="arm"}
    model,tok = load_model(args.assets/"huginn",args.device)
    at = perf_counter()
    bases, diagnostics = zip(*(fit_bases(b.attn) for b in model.transformer.core_block), strict=True)
    factor_s = perf_counter()-at
    total = 0
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r, separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=setup["wiki_revision"],wiki_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"],reference_sha256=digest(args.reference),previous_sha256=digest(args.previous),
             device=torch.musa.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__,
             numpy=np.__version__,rank=RANK,factor_s=factor_s,bases=diagnostics)
        for corpus,i,meta,cpu in documents(args,tok):
            doc = docs[corpus,i]
            labels = cpu[1:].to(args.device)
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if doc["meta"]!=meta or doc["token_sha256"]!=token_hash or doc["labels"]!=labels.tolist():
                raise ValueError("changed tokens")
            def event(**row):
                emit(corpus=corpus,i=i,**row)
            e,freq,h,kv,native,fifth,inputs = native_bank(model,cpu,doc["seed"],args.device)
            pair = ordered_candidates(native[4])[1][:,:2]
            teacher = native[8].log_softmax(-1)
            prob = teacher.exp()
            event(kind="document",token_sha256=token_hash,seed=doc["seed"],labels=labels.tolist(),pair=pair.tolist())
            for depth,logits in native.items():
                name=f"native{depth}"
                result=arm_result(logits,teacher,prob,pair,labels)
                verify_arm(result,old[corpus,i,name],(corpus,i,name))
                event(kind="arm",arm=name,**result)
            sources, measurements = forecast(model,e,h[5],kv,fifth,inputs,bases)
            event(kind="write", measurements=measurements)
            shifted = h[0]
            for d in (1,2,3,4):
                shifted=consume(model,shifted,e,freq,d,[History(*pair) for pair in kv[d+1]])
            for prefix,anchor in (("same",h[4]),("shift",shifted)):
                modes = ("cap","true_v","pred_rank") if prefix=="same" else sources
                for mode in modes:
                    checks=[] if i==0 else None
                    result=consume(model,anchor,e,freq,5,sources[mode],checks)
                    metrics=arm_result(coda(model,result,freq)[0],teacher,prob,pair,labels)
                    event(kind="arm",arm=f"{prefix}_{mode}",**metrics)
                    if checks is not None:
                        event(kind="check",arm=f"{prefix}_{mode}",errors=checks)
            total+=len(labels)
        sync(args.device)
        if total!=3584 or out.tell()>6*2**20:
            raise ValueError("evidence or position count exceeds protocol")
        emit(kind="complete",positions=total,seconds=perf_counter()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","reference","previous","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="musa")
    run(parser.parse_args())
