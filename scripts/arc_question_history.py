"""Test directly whether affordable prompt value forecasts buy correct science answers."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
import transformers

from arc_depth import SHA256, batches, materialize, option_scores, prepare
from block_evidence import captured_step, replay
from causal_control import REV
from endpoint_value_write import RANK, fit_bases
from fifth_loop_evidence import Trace
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from return_head import coda


def category(r):
    if r["change_in_correct"] == 1:
        return "corrected"
    if r["change_in_correct"] == -1:
        return "harmed"
    if r["changed"]:
        return "changed_wrong"
    return "stable_correct" if r["four_correct"] else "stable_wrong"


def sample(routes):
    strata = defaultdict(list)
    for r in routes:
        strata[category(r)].append(r["id"])
    def draw(qid):
        return hashlib.sha256(("136/"+qid).encode()).digest()
    selected = {qid: s for s, ids in strata.items() for qid in sorted(ids,key=draw)[:32]}
    if len(selected) != 160:
        raise ValueError("strata too small")
    return selected, {s:len(ids) for s,ids in strata.items()}


def fourth_pass(model,h,e,freq):
    trace = Trace(model)
    inputs = []
    def save_input(module,args):
        inputs.append(args[0])
    with ExitStack() as stack:
        trace.capture(stack)
        for block in trace.blocks:
            stack.enter_context(block.attn.register_forward_pre_hook(save_input))
        h=step(model,h,e,freq,4)
    return h,trace,inputs


def predicted_values(model, h, e, trace, inputs, bases, bank, check):
    planes, errors = {}, []
    for depth in range(5,9):
        x = model.transformer.adapter(torch.cat((h,e), dim=-1))
        planes[depth] = []
        for i, block in enumerate(trace.blocks):
            basis=bases[i]
            now=block.norm_1(x)
            dx=(now.float()-inputs[i].float()).to(now.dtype)
            code=F.linear(dx,basis.encoder).unflatten(-1,(block.attn.n_head,RANK)).transpose(1,2)
            change=code.float() @ basis.decoder.float().transpose(1,2)
            old_key,old_value=trace.kv[i]
            planes[depth].append((old_key,(old_value.float()+change).to(old_value.dtype)))
            if check and depth==5 and i==0:
                expected=(bank[5][0][1].float()-old_value.float()) @ basis.analyze.transpose(1,2)
                error=float((expected-code.float()).norm()/expected.norm().clamp_min(1e-8))
                if error>.015:
                    raise ValueError("the first projected write does not match the true next input")
                errors.append(error)
            x=replay(block,x,trace.attention[i],trace.ffn[i])
        h=x
    return planes,errors


def continue_deep(model, anchor, e, freq, start, active, sources):
    h=anchor
    rows=active[:,None,:,None]
    for depth in range(start+1,9):
        count=0
        def attend(q,k,v,*args,**kwargs):
            nonlocal count
            a,b=sources[depth][count]
            count+=1
            return native(q,torch.where(rows,k,a),torch.where(rows,v,b),*args,**kwargs)
        native=F.scaled_dot_product_attention
        with patch.object(F,"scaled_dot_product_attention",attend):
            proposed=step(model,h,e,freq,depth)
        if count!=4:
            raise ValueError("did not replace all prompt planes")
        h=torch.where(active.unsqueeze(-1),proposed,anchor)
    return h


@torch.inference_mode()
def run(args):
    torch.set_num_threads(6)
    begin=perf_counter()
    original, routes, prefixes = read(args.arc), read(args.routes), read(args.prefixes)
    if (digest(args.parquet)!=SHA256 or original[0]["sha256"]!=SHA256 or prefixes[0]["arc_sha256"]!=digest(args.arc)
            or prefixes[0]["tokenizer_sha256"]!=digest(args.assets/"huginn"/"tokenizer.json")
            or original[-1]["kind"]!="complete" or prefixes[-1]["kind"]!="complete"):
        raise ValueError("different ARC assessment")
    selected, strata=sample(routes)
    ids_saved={r["id"]:r for r in prefixes if r["kind"]=="question"}
    model,tok=load_model(args.assets/"huginn",args.device)
    records=[q for q in prepare(tok,args.parquet) if q["id"] in selected]
    bases=[fit_bases(b.attn,("output",))[0]["output"] for b in model.transformer.core_block]
    total=0
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,data_revision=original[0]["data_revision"],dataset_sha256=SHA256,
             arc_sha256=digest(args.arc),routes_sha256=digest(args.routes),prefixes_sha256=digest(args.prefixes),
             tokenizer_sha256=prefixes[0]["tokenizer_sha256"],populations=strata,rank=RANK,
             torch=str(torch.__version__),transformers=transformers.__version__,device=torch.musa.get_device_name())
        for group_id,group in enumerate(batches(records,768)):
            for q in group:
                old=ids_saved[q["id"]]
                token_hash=hashlib.sha256(json.dumps(q["choices"],separators=(",",":")).encode()).hexdigest()
                if old["full_inputs_sha256"]!=token_hash or old["gold"]!=q["gold"]:
                    raise ValueError("different full question or option sequences")
            ids,h0,indices,lengths=materialize(model,group,args.device)
            pos=torch.arange(ids.shape[-1],device=args.device)
            freq=model.freqs_cis.index_select(1,pos)
            e,_=model.embed_inputs(ids,position_ids=pos)
            starts=torch.tensor([q["start"] for q in group for _ in q["choices"]],device=args.device)
            branches=pos[None,:]>=starts[:,None]
            boundary=pos[None,:]>=starts[:,None]-1
            h=h0
            hidden,bank,scores={},{},{}
            for depth in range(1,9):
                if depth==4:
                    h,trace,inputs=fourth_pass(model,h,e,freq)
                    bank[depth]=trace.kv
                elif depth>4:
                    h,seen=captured_step(model,h,e,freq,depth)
                    bank[depth]=seen.kv
                else:
                    h=step(model,h,e,freq,depth)
                if depth in (4,6,8):
                    hidden[depth]=h
                    scores[f"native{depth}"]=option_scores(coda(model,h,freq),indices,lengths)
            def score(name,x):
                scores[name]=option_scores(coda(model,x,freq),indices,lengths)
            def frozen(d):
                return {j:bank[d] for j in range(d+1,9)}
            score("stem8",torch.where(branches.unsqueeze(-1),hidden[4],hidden[8]))
            score("branch8",continue_deep(model,hidden[4],e,freq,4,branches,frozen(4)))
            score("boundary8",continue_deep(model,hidden[4],e,freq,4,boundary,frozen(4)))
            score("six_boundary8",continue_deep(model,hidden[6],e,freq,6,boundary,frozen(6)))
            forecast,errors=predicted_values(model,hidden[4],e,trace,inputs,bases,bank,group_id==0)
            score("forecast",continue_deep(model,hidden[4],e,freq,4,boundary,forecast))
            actual_v={j:[(k4,v) for (k4,_),(_,v) in zip(bank[4],bank[j],strict=True)] for j in range(5,9)}
            score("true_v",continue_deep(model,hidden[4],e,freq,4,boundary,actual_v))
            exact=continue_deep(model,hidden[4],e,freq,4,boundary,bank)
            score("true_kv",exact)
            check=torch.where(boundary.unsqueeze(-1),exact,hidden[8])
            if not torch.equal(check,hidden[8]):
                raise ValueError("fully supplied question history differs from native eight on answer nodes")
            offset=0
            for q in group:
                count=len(q["choices"])
                emit(kind="question",id=q["id"],gold=q["gold"],char_lengths=q["lengths"],stratum=selected[q["id"]],
                     scores={n:v[offset:offset+count] for n,v in scores.items()})
                offset+=count
            if errors:
                emit(kind="check",group=group_id,first_source_errors=errors)
            total+=len(group)
        sync(args.device)
        if total!=160 or out.tell()>2*2**20:
            raise ValueError("incomplete ARC sample or evidence cap")
        emit(kind="complete",questions=total,seconds=perf_counter()-begin)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("assets","parquet","arc","routes","prefixes","output"):
        p.add_argument(s,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
