"""Evaluate current-gate finite updates and quantized dense response on their own causal paths."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from delayed_secants import attention_history, measure_core
from gate_transport_fit import RANK, unpack
from logit_direction import digest, read

MODES = ("fresh_replay", "fifth_replay", "dense4", "dense_bf", "linear128", "gates128",
         "input128", "output128", "full_ffn", "dense4_fifth", "gates128_fifth")
NATIVE = ("native4", "native5", "native6", "native8")


def activate(g, u):
    return F.silu(g) * u


def gate_change(base, shifts):
    gate, up = base.float().chunk(2, dim=-1)
    dg, du = shifts.float().chunk(2, dim=-1)
    return activate(gate+dg, up+du) - activate(gate, up)


@dataclass
class Transport:
    u: torch.Tensor
    v: torch.Tensor
    fc_u: torch.Tensor
    v_down: torch.Tensor
    small: torch.Tensor
    dense4: torch.Tensor
    dense_bf: torch.Tensor


def operators(block, archive, device):
    def tensor(name):
        return torch.from_numpy(archive[name]).to(device, torch.bfloat16)
    u, v = tensor("left"), tensor("right")
    dense = unpack(archive["packed"], archive["scales"], len(u))
    return Transport(u, v, (block.mlp.fc.weight.float() @ u.float()).to(torch.bfloat16),
                     (v.float().T @ block.mlp.proj.weight.float()).to(torch.bfloat16), tensor("small"),
                     torch.from_numpy(dense).to(device, torch.bfloat16), tensor("dense"))


def with_gates(model, h, e, freq, depth, history=None):
    gates = []
    with ExitStack() as ctx:
        for block in model.transformer.core_block:
            ctx.enter_context(block.mlp.fc.register_forward_hook(lambda m, a, out: gates.append(out)))
        state, stages, kv = measure_core(model, h, e, freq, depth, history)
    if len(gates) != len(kv):
        raise ValueError("missing temporary gate projections")
    return state, stages, kv, gates


def advance(model, injected, stages, gates, ops, mode, audits):
    h = injected
    for layer, (block, gate, op) in enumerate(zip(model.transformer.core_block, gates, ops, strict=True)):
        attn, base = stages[2*layer:2*layer+2]
        middle = block.norm_2(h + attn.value)
        source = block.norm_3(middle)
        delta = source.float() - base.source.float()
        if mode == "full_ffn":
            result = block.mlp(source)
        elif mode == "replay":
            result = base.value
        else:
            if mode == "dense4" or mode == "dense_bf":
                matrix = op.dense4 if mode == "dense4" else op.dense_bf
                diff = F.linear(delta.to(matrix.dtype), matrix).float()
            elif mode == "output128":
                full = block.mlp(source).float() - base.value.float()
                diff = (full @ op.v.float()) @ op.v.float().T
            else:
                coord = delta @ op.u.float()
                if mode == "linear128":
                    diff = (coord @ op.small.float()) @ op.v.float().T
                elif mode == "input128":
                    tested = (base.source.float() + coord @ op.u.float().T).to(source.dtype)
                    diff = block.mlp(tested).float() - base.value.float()
                elif mode == "gates128":
                    activation_diff = gate_change(gate, F.linear(coord, op.fc_u.float()))
                    diff = F.linear(activation_diff, op.v_down.float()) @ op.v.float().T
                    if audits is not None:
                        t = min(41, diff.shape[1]-1)
                        dx = op.u.float() @ coord[0, t]
                        direct = gate_change(gate[0, t], block.mlp.fc.weight.float() @ dx)
                        projected = op.v.float() @ (op.v.float().T @ (block.mlp.proj.weight.float() @ direct))
                        rel = float((diff[0, t]-projected).norm()/projected.norm().clamp_min(1e-8))
                        if rel > .025:
                            raise ValueError(f"compressed-gate check failed at layer {layer}: {rel}")
                        audits.append(rel)
                else:
                    raise ValueError(f"unknown response {mode}")
            result = (base.value.float()+diff).to(h.dtype)
        h = block.norm_4(middle + result)
    return h


def check():
    torch.manual_seed(143)
    d, width, r = 15, 27, 5
    u, v = (torch.linalg.qr(torch.randn(d,r,dtype=torch.float64)).Q for _ in range(2))
    fc, down = torch.randn(2*width, d, dtype=torch.float64), torch.randn(d, width, dtype=torch.float64)
    x0, delta = torch.randn(2,d,dtype=torch.float64)
    coord = u.T@delta
    base, shift = fc@x0, (fc@u)@coord
    compact = v@((v.T@down).float() @ gate_change(base, shift)).double()
    g0, up0 = base.chunk(2)
    g1, up1 = (fc@(x0+u@coord)).chunk(2)
    wanted = v@(v.T@(down@(activate(g1, up1)-activate(g0, up0))))
    if not torch.allclose(wanted, compact, rtol=1e-5, atol=1e-5) or gate_change(base, shift*0).count_nonzero():
        raise ValueError("candidate gate algebra differs")
    print("full gate evaluation and factored difference agree on independent inputs", flush=True)


@torch.inference_mode()
def run(args):
    from candidate_margins import documents
    from causal_control import REV
    from distributed_refresh import arm_result, verify_arm
    from huginn_runtime import initial, load_model, step, sync
    from return_head import coda

    start = perf_counter()
    torch.set_num_threads(4)
    rows = read(args.reference)
    fit = json.loads(args.fit.read_text())
    capture = json.loads(args.capture.read_text())
    if (rows[-1]["positions"] != 3584 or rows[0]["revision"] != REV or capture["reference_sha256"] != digest(args.reference)
            or fit["capture_sha256"] != digest(args.capture) or capture["protocol_sha256"] != digest(args.protocol)
            or digest(args.books) != rows[0]["pg19_panel_sha256"] or digest(args.assets/"test.parquet") != rows[0]["wiki_test_sha256"]):
        raise ValueError("model, final weights or sources differ")
    refs = {(r["corpus"],r["i"],r["arm"]):r for r in rows if r["kind"]=="arm" and r["arm"] in (*NATIVE,"fresh_replay","fifth_replay")}
    docs = {(r["corpus"],r["i"]):r for r in rows if r["kind"]=="document"}
    model, tok = load_model(args.assets/"huginn", args.device)
    ops = []
    for block, record in zip(model.transformer.core_block, fit["layers"], strict=True):
        path = args.weights/record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError("fitted matrices differ")
        with np.load(path, allow_pickle=False) as archive:
            ops.append(operators(block, archive, args.device))
    nonlinear_bytes = sum(sum(getattr(op, key).numel()*getattr(op,key).element_size()
                              for key in ("u","v","fc_u","v_down")) for op in ops)
    dense_bytes = sum(r["packed_bytes"] for r in fit["layers"])
    if max(nonlinear_bytes, dense_bytes) > 97_497_266:
        raise ValueError("calibrated operators exceed the matrix budget")

    count = 0
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=rows[0]["wiki_revision"],device=torch.musa.get_device_name(),
             reference_sha256=digest(args.reference),fit_sha256=digest(args.fit),capture_sha256=digest(args.capture),
             protocol_sha256=digest(args.protocol),bytes=dict(gates=nonlinear_bytes,dense4=dense_bytes))
        for corpus, i, meta, cpu in documents(args,tok):
            doc = docs[corpus,i]
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            labels = cpu[1:].to(args.device)
            if doc["token_sha256"]!=token_hash or doc["meta"]!=meta or token_hash in capture["documents"]:
                raise ValueError("evaluation identity differs or overlaps with training")
            pos = torch.arange(len(labels),device=args.device)
            freq = model.freqs_cis.index_select(1,pos)
            e,_ = model.embed_inputs(cpu[None,:-1].to(args.device),position_ids=pos)
            h = initial(model,e,doc["seed"])
            for depth in range(1,5):
                h = step(model,h,e,freq,depth)
            h4 = h
            h5,fifth,_,gates5 = with_gates(model,h4,e,freq,5)
            h6,_,kv,_ = with_gates(model,h5,e,freq,6)
            with attention_history() as coda_kv:
                native6 = coda(model,h6,freq)[0]
            h7 = step(model,h6,e,freq,7)
            h8 = step(model,h7,e,freq,8)
            native8 = coda(model,h8,freq)[0]
            p8,p6 = native8.log_softmax(-1),native6.log_softmax(-1)
            teacher, teacher6 = p8.exp(),p6.exp()
            pair = torch.tensor(doc["pair"],device=args.device)

            def event(**record):
                emit(corpus=corpus,i=i,**record)

            def evaluate(name,logits):
                scores = arm_result(logits,p8,teacher,pair,labels)
                if (corpus,i,name) in refs:
                    verify_arm(scores,refs[corpus,i,name],(corpus,i,name))
                kl6 = (teacher6*(p6-logits.log_softmax(-1))).sum(-1)
                event(kind="arm",arm=name,**scores,kl6=kl6.tolist())

            event(kind="document",token_sha256=token_hash,seed=doc["seed"],labels=labels.tolist())
            for depth,logits in ((4,coda(model,h4,freq)[0]),(5,coda(model,h5,freq)[0]),(6,native6),(8,native8)):
                evaluate(f"native{depth}",logits)
            _,provisional,_,gates6 = with_gates(model,h4,e,freq,6,kv)
            injected = model.transformer.adapter(torch.cat((h5,e),-1))
            errors = [] if i==0 else None
            for name in MODES:
                from_fifth = name in ("fifth_replay","dense4_fifth","gates128_fifth")
                stages,gates = (fifth,gates5) if from_fifth else (provisional,gates6)
                mode = "replay" if name.endswith("replay") else name.removesuffix("_fifth")
                state = advance(model,injected,stages,gates,ops,mode,errors if name=="gates128" else None)
                with attention_history(coda_kv):
                    logits = coda(model,state,freq)[0]
                evaluate(name,logits)
            event(kind="audit",gate_relative_errors=errors)
            count += len(labels)
        sync(args.device)
        if count != 3584 or file.tell() > 6*2**20:
            raise ValueError("incomplete or oversized panel")
        emit(kind="complete",positions=count,seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","reference","capture","fit","protocol","weights","output"):
        p.add_argument(name,type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.check:
        check()
    else:
        run(args)
