"""Distribute one block's physical matrix budget across all four Huginn blocks."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from torch.nn import functional as F

from block_evidence import costs
from candidate_margins import documents
from causal_control import REV
from fifth_loop_evidence import Trace
from gate_curvature import ordered_candidates
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from observable_neurons import capture, sensitivity, square_norm
from query_direction import rotated_query
from return_head import coda


MODES = ("fixed", "spread", "all_heads", "ffn_only", "privileged", "dense_mixed", "full")


def allocation(mode, layer, heads, neurons):
    if (heads, neurons) != (55, 17920):
        raise ValueError("unpriced geometry")
    if mode == "full":
        return heads, neurons
    if mode == "all_heads":
        return heads, 1840
    if mode == "ffn_only":
        return 0, 5360
    return (14 if layer < 3 else 13), neurons // 4


def records(model, h, embeds, freq, depth):
    trace = Trace(model)
    attention_x, attention_y = [], []
    def save(dest):
        def hook(module, args):
            dest.append(args[0])
        return hook
    with ExitStack() as stack:
        trace.capture(stack)
        gates = capture(stack, [b.mlp for b in trace.blocks])
        for b in trace.blocks:
            stack.enter_context(b.attn.register_forward_pre_hook(save(attention_x)))
            stack.enter_context(b.attn.proj.register_forward_pre_hook(save(attention_y)))
        h = step(model, h, embeds, freq, depth)
    return h, trace, gates, attention_x, attention_y


def squared_distance(x, other):
    return (x.float()-other.float()).square().sum(-1, keepdim=True)


@dataclass
class LastInput:
    anchor: torch.Tensor
    latest: torch.Tensor | None = None
    mask: torch.Tensor | None = None

    def distance(self, x):
        anchor = squared_distance(x, self.anchor)
        if self.latest is None:
            return anchor
        return torch.where(self.mask, squared_distance(x, self.latest), anchor)


@dataclass
class Branches:
    head_x: LastInput
    heads: torch.Tensor
    head_rate: torch.Tensor
    attention: torch.Tensor
    ffn_x: LastInput
    gates: torch.Tensor
    up: torch.Tensor
    activations: torch.Tensor
    ffn: torch.Tensor


def prepare(third, fourth):
    _, _, _, x3, y3 = third
    _, trace, gates, x4, y4 = fourth
    states = []
    for i, block in enumerate(trace.blocks):
        split = (block.attn.n_head, block.attn.head_dim)
        head3, head4 = (y[i].unflatten(-1, split) for y in (y3, y4))
        rate = (head4.float()-head3.float()).square().sum(-1)/squared_distance(x4[i], x3[i]).clamp_min(1e-12)
        g = gates[i]
        states.append(Branches(LastInput(x4[i]), head4, rate, trace.attention[i], LastInput(g.x),
                               g.g, g.u, g.a, trace.ffn[i]))
    return states


def weight_statistics(block):
    wg, wu = block.mlp.fc.weight.chunk(2, dim=0)
    moment = []
    for g, u in zip(wg.split(256), wu.split(256), strict=True):
        g, u = g.float(), u.float()
        moment.append(torch.stack((g.square().sum(1), (g*u).sum(1), u.square().sum(1)), -1))
    down = block.mlp.proj.weight.float().square().sum(0)
    head = block.attn.proj.weight.float().square().sum(0).unflatten(0, (block.attn.n_head, -1)).sum(-1)
    return torch.cat(moment), down, head


def select(power, keep, mode, layer):
    width = power.shape[-1]
    if keep in (0, width):
        return torch.full_like(power, keep == width, dtype=torch.bool)
    if mode == "fixed":
        mask = torch.arange(width, device=power.device) % 4 == layer
        if int(mask.sum()) != keep:
            raise ValueError("wrong static number of coordinates")
        return mask.expand_as(power)
    indices = power.topk(keep, sorted=False).indices
    return torch.zeros_like(power, dtype=torch.bool).scatter_(-1, indices, True)


def projected(module, output, old, fresh, mask, dense, full):
    m = mask.unsqueeze(-1) if old.ndim == mask.ndim+1 else mask
    mixed = torch.where(m, fresh, old)
    values = mixed.flatten(2) if mixed.ndim == 4 else mixed
    if full or dense:
        return module(values), mixed
    delta = torch.where(m, (fresh.float()-old.float()).to(old.dtype), 0.)
    change = module(delta.flatten(2) if delta.ndim == 4 else delta)
    return (output.float()+change.float()).to(old.dtype), mixed


def relative(a, b):
    return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-8))


def physical_check(block, freq, kv, t, ax, fx, state, heads, ao, fresh_h, neurons, fo, fresh_a):
    """Re-read only the selected rows/columns for one current token and its causal history."""
    attn, mlp = block.attn, block.mlp
    hids = heads[0,t].nonzero().flatten()
    rows = (hids[:,None]*attn.head_dim+torch.arange(attn.head_dim, device=ax.device)).flatten()
    q = F.linear(ax[:,t:t+1], attn.Wqkv.weight.index_select(0, rows)).unflatten(-1, (len(hids),attn.head_dim))
    q = (q+attn.qk_bias[:1].index_select(2,hids)).to(q.dtype)
    rotate = attn.forward.__globals__["apply_rotary_emb_complex_like"]
    q = rotate(q, q, freq[:,t:t+1])[0].transpose(1,2)
    keys, vals = (v[:, :, :t+1].index_select(1, hids) for v in kv)
    result = F.scaled_dot_product_attention(q, keys, vals, is_causal=False, dropout_p=0.)[0,:,0]
    diff = (result.float()-state.heads[0,t,hids].float()).to(q.dtype).flatten()
    a = (state.attention[0,t].float()+F.linear(diff, attn.proj.weight.index_select(1, rows)).float()).to(q.dtype)
    ids = neurons[0,t].nonzero().flatten()
    both = torch.cat((ids, ids+mlp.proj.weight.shape[1]))
    gate, up = F.linear(fx[0,t], mlp.fc.weight.index_select(0,both)).chunk(2)
    actual = mlp.nonlin(gate)*up
    diff = (actual.float()-state.activations[0,t,ids].float()).to(fx.dtype)
    f = (state.ffn[0,t].float()+F.linear(diff, mlp.proj.weight.index_select(1,ids)).float()).to(fx.dtype)
    return dict(heads=len(hids), neurons=len(ids), attention=relative(a,ao[0,t]), ffn=relative(f,fo[0,t]),
                head_values=relative(result,fresh_h[0,t,hids]), activations=relative(actual,fresh_a[0,t,ids]))


def advance(blocks, adapter, embeds, h, freq, kv, states, stats, mode, audit=False, history_reader=None, ffn_count=None,
            head_counts=None, attention_response=None):
    x = adapter(torch.cat((h, embeds), dim=-1))
    updated, checks, retained = [], [], []
    for i, (b, state, stat) in enumerate(zip(blocks, states, stats, strict=True)):
        moments, down, head_weight = stat
        nh, nf = allocation(mode, i, b.attn.n_head, b.mlp.proj.weight.shape[1])
        if head_counts is not None:
            nh = head_counts[i]
        if ffn_count is not None:
            nf = ffn_count
        ax = b.norm_1(x)
        hd = state.head_x.distance(ax)
        ay = state.heads
        planned = None
        if nh:
            q = rotated_query(b.attn, ax, freq)
            history = kv[i]
            if history_reader is not None or attention_response is not None:
                if mode == "privileged":
                    raise ValueError("write decisions require an observable head selection")
                planned = select(state.head_rate*hd*head_weight, nh, mode, i)
            if history_reader is not None:
                history = history_reader(i, b.attn, ax, freq, history, q, planned)
            if attention_response is None:
                y = F.scaled_dot_product_attention(q, *history, is_causal=True, dropout_p=0.)
            else:
                y = attention_response(i, b.attn, ax, freq, history, q, planned)
            ay = y.transpose(1,2).contiguous()
        head_delta = (ay.float()-state.heads.float()).square().sum(-1)
        hp = head_delta if mode == "privileged" else state.head_rate*hd
        hm = select(hp*head_weight, nh, mode, i) if planned is None else planned
        if nh:
            ao, new_heads = projected(b.attn.proj,state.attention,state.heads,ay,hm,mode=="dense_mixed",nh==b.attn.n_head)
        else:
            ao, new_heads = state.attention, state.heads
        r = b.norm_2(x + ao)
        fx = b.norm_3(r)
        gate, up = b.mlp.fc(fx).chunk(2, -1)
        activation = b.mlp.nonlin(gate)*up
        fdelta = (activation.float()-state.activations.float()).square()
        if mode == "privileged":
            fp = fdelta
        else:
            fp = square_norm(*sensitivity(state.gates.float(),state.up.float()),moments).clamp_min(0.) * state.ffn_x.distance(fx)
        fm = select(fp*down, nf, mode, i)
        fo, mixed_a = projected(b.mlp.proj,state.ffn,state.activations,activation,fm,
                                mode=="dense_mixed",nf==b.mlp.proj.weight.shape[1])
        if audit:
            v = physical_check(b,freq,kv[i],min(41,x.shape[1]-1),ax,fx,state,hm,ao,ay,fm,fo,activation)
            if max(v[k] for k in ("attention","ffn","head_values","activations")) > .03:
                raise ValueError(f"physical submatrix differs: {v}")
            checks.append(dict(layer=i, **v))
        energy = head_delta*head_weight
        fe = fdelta*down
        retained.append(torch.stack(((energy*hm).sum(), energy.sum(), (fe*fm).sum(), fe.sum())))
        rate = torch.where(hm, head_delta/hd.clamp_min(1e-12), state.head_rate)
        updated.append(Branches(LastInput(state.head_x.anchor,ax,hm), new_heads, rate, ao,
            LastInput(state.ffn_x.anchor,fx,fm), torch.where(fm,gate,state.gates), torch.where(fm,up,state.up), mixed_a, fo))
        x = b.norm_4(r+fo)
    return x, updated, checks, torch.stack(retained).sum(0).tolist()


def native_observations(model, cpu, seed, device):
    pos = torch.arange(len(cpu)-1, device=device)
    freq = model.freqs_cis.index_select(1,pos)
    e,_ = model.embed_inputs(cpu[None,:-1].to(device),position_ids=pos)
    h = initial(model,e,seed)
    for depth in (1,2):
        h = step(model,h,e,freq,depth)
    third = records(model,h,e,freq,3)
    fourth = records(model,third[0],e,freq,4)
    states = prepare(third,fourth)
    h4, trace = fourth[:2]
    natives = {4:coda(model,h4,freq)[0]}
    h = h4
    for depth in range(5,9):
        h = step(model,h,e,freq,depth)
        if depth != 7:
            natives[depth] = coda(model,h,freq)[0]
    return e, freq, h4, trace.kv, states, natives


def arm_result(logits, teacher, prob, pair, labels):
    lp = logits.log_softmax(-1)
    margin = logits.gather(1,pair)
    return dict(chosen=logits.argmax(-1).tolist(),kl=(prob*(teacher-lp)).sum(-1).tolist(),
                nll=(-lp.gather(1,labels[:,None])[:,0]).tolist(),margin=(margin[:,0]-margin[:,1]).tolist())


def verify_arm(current, previous, where):
    if (current["chosen"]!=previous["chosen"] or current["margin"]!=previous["margin"] or any(
            abs(a-b)>1e-5 for field in ("nll","kl") for a,b in zip(current[field],previous[field],strict=True))):
        raise ValueError(f"control mismatch at {where}")


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(6)
    ref, past = read(args.reference), read(args.previous)
    setup = ref[0]
    if (past[-1]["kind"] != "complete" or ref[-1]["kind"] != "complete" or setup["revision"] != REV
            or digest(args.reference) != past[0]["reference_sha256"] or digest(args.books) != setup["pg19_panel_sha256"]
            or digest(args.assets/"test.parquet") != setup["wiki_test_sha256"]):
        raise ValueError("different checkpoint or panel")
    docs = {(r["corpus"],r["i"]):r for r in ref if r["kind"]=="document"}
    old = {(r["corpus"],r["i"],r["arm"]):r for r in past if r["kind"]=="arm"}
    model,tok = load_model(args.assets/"huginn",args.device)
    blocks = model.transformer.core_block
    stats = [weight_statistics(b) for b in blocks]
    n = 0
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup",revision=REV,wiki_revision=setup["wiki_revision"],wiki_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"],previous_sha256=digest(args.previous),reference_sha256=digest(args.reference),
             torch=str(torch.__version__),transformers=transformers.__version__,device=torch.musa.get_device_name(),
             matrix_bytes=costs(model), statistic_bytes=sum(a.numel()*a.element_size() for b in stats for a in b), modes=MODES,
             allocations={m:[allocation(m,i,55,17920) for i in range(4)] for m in MODES})
        for corpus,i,meta,cpu in documents(args,tok):
            doc = docs[corpus,i]
            tokhash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if cpu[1:].tolist() != doc["labels"] or tokhash!=doc["token_sha256"] or meta!=doc["meta"]:
                raise ValueError("text identity differs")
            def event(**row):
                emit(corpus=corpus,i=i,**row)
            labels = cpu[1:].to(args.device)
            e, freq, h4, kv, initial_states, natives = native_observations(model,cpu,doc["seed"],args.device)
            teacher = natives[8].log_softmax(-1)
            prob = teacher.exp()
            pair = ordered_candidates(natives[4])[1][:,:2]
            event(kind="document",token_sha256=tokhash,seed=doc["seed"],labels=labels.tolist(),pair=pair.tolist())
            def score(label, logits, source=None):
                result=arm_result(logits,teacher,prob,pair,labels)
                if source:
                    verify_arm(result,old[corpus,i,source],(corpus,i,label))
                event(kind="arm",arm=label,**result)
            for depth,value in natives.items():
                score(f"native{depth}",value,f"native{depth}")
            for mode in MODES:
                h, states = h4, initial_states
                for k in (1,2):
                    h,states,check,en = advance(blocks,model.transformer.adapter,e,h,freq,kv,states,stats,mode,
                                                 audit=mode=="spread" and i==0)
                    score(f"{mode}{k}",coda(model,h,freq)[0],"mask15" if mode=="full" and k==1 else None)
                    event(kind="refresh",mode=mode,k=k,weighted_energy=en,physical_check=check)
            n += len(labels)
        sync(args.device)
        if n != 3584 or out.tell()>8*2**20:
            raise ValueError("wrong number of positions or evidence exceeded budget")
        emit(kind="complete",positions=n,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","reference","previous","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
