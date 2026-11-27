"""Query the known prefix with each proposed successor's first native attention layer."""

import argparse
import json
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from candidate_margins import documents
from causal_control import REV, TRAIN_HASH
from gate_curvature import ordered_candidates
from huginn_runtime import article_panel, initial, load_model, step, sync
from logit_direction import digest, read
from midpoint_response import token_digest
from return_head import coda


WIDTH = 8
WINDOW = 16


class FirstRead:
    def __init__(self, model):
        self.model = model
        self.block = model.transformer.prelude[0]
        self.attn = self.block.attn
        self.heads, self.dim = self.attn.n_head, self.attn.head_dim
        if self.heads != self.attn.n_kv_heads:
            raise ValueError("native grouped-query layout changed")

    def lexical(self, ids, pos, dual=True):
        # The candidate axis is a batch of disjoint hypothetical streams.
        block, attn = self.block, self.attn
        emb = self.model.transformer.wte(ids) * self.model.emb_scale
        shape = (*ids.shape,self.heads,self.dim)
        q,k,v = [s.reshape(shape) for s in attn.Wqkv(block.norm_1(emb)).split(attn.chunks, dim=-1)]
        qb,kb = attn.qk_bias.split(1,dim=0)
        q,k = (q+qb).to(q.dtype), (k+kb).to(k.dtype)
        freq = self.model.freqs_cis.index_select(1,pos)
        rotate = attn.forward.__globals__["apply_rotary_emb_complex_like"]
        q,k = rotate(q.transpose(0,1),k.transpose(0,1),freq)
        q,k = q.transpose(0,1).float(), k.transpose(0,1).float()
        row = None
        if dual:
            row = F.linear(self.model.lm_head.weight[ids], attn.proj.weight.T).reshape(shape).float()
        return q,k,v.float(),row

    def lookup(self, hypothesis, prefix, root_dual):
        q,k,v,row = hypothesis
        history_k,history_v = prefix
        t = torch.arange(len(q),device=q.device)
        backward = torch.arange(WINDOW-1,-1,-1,device=q.device)
        past = t[:,None] - backward[None,:]
        valid = past >= 0
        past = past.clamp_min(0)
        score = torch.einsum("tkhd,twhd->tkhw",q,history_k[past]) / sqrt(self.dim)
        score = score.masked_fill(~valid[:,None,None,:],-1e30)
        self_score = (q*k).sum(-1)/sqrt(self.dim)
        probs = torch.cat((score,self_score[...,None]),dim=-1).softmax(-1)
        write = torch.einsum("tkhw,twhd->tkhd",probs[...,:-1],history_v[past]) + probs[...,-1:]*v
        shift = write - v
        statistics = (
            score.logsumexp(-1) - self_score - valid.sum(-1).float().log()[:,None,None],
            probs[...,WINDOW-4:WINDOW].sum(-1),
            (shift*v).sum(-1)/v.norm(dim=-1).clamp_min(1e-8),
            (shift*row).sum(-1),
            (shift*root_dual).sum(-1),
        )
        return torch.cat(statistics,dim=-1), write, shift


def profile(model, sensor, ids, candidates, wrong, native_write, check):
    pos = torch.arange(len(ids),device=ids.device)
    actual = sensor.lexical(ids[:,None],pos)
    root = actual[3]
    prefix = (actual[1][:,0],actual[2][:,0])
    q,k,v,adjoint = sensor.lexical(candidates,pos+1)
    lexical = torch.cat((q.norm(dim=-1),k.norm(dim=-1),v.norm(dim=-1),(q*k).sum(-1)/sqrt(sensor.dim)),dim=-1)
    real, _, shift = sensor.lookup((q,k,v,adjoint),prefix,root)
    swapped,_,_ = sensor.lookup((q,k,v,adjoint), (wrong[0][:len(pos)],wrong[1][:len(pos)]), root)
    audit = {}
    if check:
        # These true next tokens are used only for an independent structural check.
        early = min(WINDOW-1,len(pos)-1)
        hypothesis = sensor.lexical(ids[1:early+1,None],pos[1:early+1])
        _, writing, _ = sensor.lookup(hypothesis,tuple(s[:early] for s in prefix),root[:early])
        expected = native_write[1:early+1].float()
        rel = (writing[:,0].flatten(1)-expected).norm()/expected.norm()
        x = shift[len(pos)//2,:2].flatten(1)
        direction = model.lm_head.weight[candidates[len(pos)//2,:2]].float()
        native_proj = F.linear(x,sensor.attn.proj.weight.float())
        direct = (native_proj*direction).sum(-1)
        folded = (shift[len(pos)//2,:2]*adjoint[len(pos)//2,:2]).sum((-1,-2))
        denom = (native_proj.norm(dim=-1)*direction.norm(dim=-1)).clamp_min(1e-10)
        error = ((folded-direct).abs()/denom).max()
        audit = dict(native_attention_relative=float(rel), dual_error_relative_to_norms=float(error),
                     direct=direct.tolist(), folded=folded.tolist())
        if rel>.012 or error>.001:
            raise ValueError(f"native attention or contracted rows changed: {audit}")
    return lexical, real, swapped, audit


@torch.inference_mode()
def main(args):
    started = perf_counter()
    reference = read(args.panel)
    setup = reference[0]
    if (reference[-1]["kind"] != "complete" or setup["revision"] != REV or digest(args.train) != TRAIN_HASH
            or digest(args.books) != setup["pg19_panel_sha256"] or digest(args.assets/"test.parquet") != setup["wiki_test_sha256"]):
        raise ValueError("model or corpus mismatch")
    seen = {(r["corpus"],r["i"]):r for r in reference if r["kind"]=="document"}
    choices = {(r["corpus"],r["i"],r["arm"]):r["chosen"] for r in reference if r["kind"]=="arm"}
    model,tok = load_model(args.assets/"huginn","musa")
    sensor = FirstRead(model)
    calibration = article_panel(args.train,tok,64,40,179001)
    donors = article_panel(args.train,tok,256,2,179002,exclude_titles=[m["article"] for m,_ in calibration])
    donor_kv = []
    for _,cpu in donors:
        z = cpu[:-1].to("musa")
        _,k,v,_ = sensor.lexical(z[:,None],torch.arange(len(z),device=z.device),dual=False)
        donor_kv.append((k[:,0],v[:,0]))
    cases = [("train",i,meta,cpu) for i,(meta,cpu) in enumerate(calibration)] + list(documents(args,tok))
    args.scratch.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",buffering=1) as out:
        def emit(**values):
            out.write(json.dumps(values,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup",revision=REV,train_sha256=TRAIN_HASH,wiki_revision=setup["wiki_revision"],
             test_sha256=setup["wiki_test_sha256"],pg19_sha256=setup["pg19_panel_sha256"],
             protocol_sha256=digest(args.protocol),panel_sha256=digest(args.panel),script_sha256=digest(Path(__file__)),
             donors=[m for m,_ in donors],width=WIDTH,window=WINDOW,heads=sensor.heads,head_dim=sensor.dim,
             torch=str(torch.__version__),transformers=transformers.__version__,card=torch.musa.get_device_name())
        for index,(domain,i,meta,cpu) in enumerate(cases):
            key = domain,i
            identity = token_digest(cpu)
            seed = 179100+i if domain=="train" else seen[key]["seed"]
            if domain!="train" and (seen[key]["token_sha256"]!=identity or seen[key]["meta"]!=meta):
                raise ValueError("native test document mismatch")
            ids = cpu.to("musa")
            pos = torch.arange(len(ids)-1,device=ids.device)
            freq = model.freqs_cis.index_select(1,pos)
            captured = []
            def save_write(module, inputs):
                captured.append(inputs[0][0])
            with sensor.attn.proj.register_forward_pre_hook(save_write):
                e,_ = model.embed_inputs(ids[None,:-1],position_ids=pos)
            h = initial(model,e,seed)
            lp = {}
            for depth in range(1,9):
                h = step(model,h,e,freq,depth)
                if depth in (4,5,6,8):
                    raw = coda(model,h,freq)[0]
                    if depth==4:
                        _,top = ordered_candidates(raw)
                        candidates = top[:,:WIDTH]
                        outside = top[:,WIDTH]
                        gap = raw.gather(1,candidates[:,:2]).diff(dim=1).neg().flatten()
                    if domain!="train" and raw.argmax(-1).tolist()!=choices[key+(f"bf{depth}",)]:
                        raise ValueError("native depth or deterministic tie changed")
                    lp[depth] = raw.log_softmax(-1)
            lexical, real, swapped, audit = profile(model,sensor,ids[:-1],candidates,donor_kv[index%2],captured[0],i==0)
            arrays = dict(ids=candidates,labels=ids[1:],gap=gap,outside=outside,
                          outside_lp=lp[4].gather(1,outside[:,None]).flatten(),
                          p4=lp[4].gather(1,candidates),p8=lp[8].gather(1,candidates),
                          lexical=lexical.half(),real=real.half(),swapped=swapped.half())
            for depth,q in lp.items():
                arrays[f"kl{depth}"] = (lp[8].exp()*(lp[8]-q)).sum(-1)
                arrays[f"nll{depth}"] = -q.gather(1,ids[1:,None]).flatten()
                arrays[f"top{depth}"] = q.argmax(-1)
            path = args.scratch/f"{domain}-{i:02d}.npz"
            host = {k:v.cpu().numpy() for k,v in arrays.items()}
            if not all(np.isfinite(v).all() for v in host.values()):
                raise ValueError("non-finite stored features")
            with path.open("xb") as f:
                np.savez(f,**host)
            emit(kind="document",domain=domain,i=i,meta=meta,seed=seed,tokens_sha256=identity,
                 positions=len(pos),scratch_name=path.name,raw_sha256=digest(path),sample={
                     k:host[k][0,:2,:6].tolist() for k in ("real","swapped","lexical")},audit=audit)
            if torch.musa.max_memory_allocated()>24*2**30:
                raise MemoryError("card cap exceeded")
        sync("musa")
        emit(kind="complete",documents=len(cases),seconds=perf_counter()-started,peak=torch.musa.max_memory_allocated())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("assets","train","books","panel","protocol","scratch","output"):
        p.add_argument(arg,type=Path)
    main(p.parse_args())
