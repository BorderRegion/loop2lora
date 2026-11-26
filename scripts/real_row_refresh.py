"""Build a causal sparse third prompt pass with fresh active KV and reused inactive KV."""

import argparse
import json
from itertools import groupby
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import recurrent_prefill
from block_replacement import BLOCK, KEEP, LAYERS
from core_depth_report import read
from huginn_runtime import sync
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_transport import projected_pair
from recurrent_prefill import SharedPromptBank, prompt_sources, quality, run_request
from request_budget import fused


native_build = recurrent_prefill.build


def two_prompt_states(model,ids,positions):
    with patch.object(model.model,"total_ut_steps",2):
        _,states,_=model.model(input_ids=ids[None],attention_mask={"full_attention":None},use_cache=False)
    return states


def segments(block_ids, block):
    runs = []
    for _, group in groupby(enumerate(block_ids), key=lambda v:v[1]-v[0]):
        series = [b for _,b in group]
        runs.append((series[0]*block, (series[-1]+1)*block))
    return runs


def select_changes(older, newer, tokenwise, block=BLOCK, keep=KEEP):
    """Rank normalized loop-end changes while bounding FP32 workspace."""
    n = newer.shape[1]
    if older.shape != newer.shape or newer.shape[0] != 1 or n % block or keep % block:
        raise ValueError("incompatible loop states or row budget")
    if not 2 * block <= keep <= n:
        raise ValueError("cannot retain both boundaries")
    activity = []
    for start in range(0, n, 1024):
        recent = newer[0, start:start+1024].float()
        delta = recent - older[0, start:start+1024].float()
        activity.append(delta.norm(dim=-1) / (recent.norm(dim=-1) + 1e-8))
    scores = torch.cat(activity)
    if not tokenwise:
        scores = scores.reshape(-1, block).mean(-1)
    edge = block if tokenwise else 1
    budget = keep if tokenwise else keep // block
    interior = scores[edge:-edge].topk(budget-2*edge).indices + edge
    return torch.cat((torch.arange(edge, device=scores.device), interior.sort().values,
                      torch.arange(len(scores)-edge, len(scores), device=scores.device)))


def flash(q, k, v, causal, scale):
    result = torch.ops.aten._scaled_dot_product_attention_flash_musa(q,k,v,None,0.,causal,False,scale=scale)
    return result[0], result[1]


def active_attention(q, k, v, runs, scale, backend):
    cursor, parts = 0, []
    for lo,hi in runs:
        width = hi-lo
        query = q[:,:,cursor:cursor+width]
        cursor += width
        if backend=="aligned" or lo==0:
            out, _ = flash(query,k[:,:,:hi],v[:,:,:hi],True,scale)
        else:
            local,lse = flash(query,k[:,:,lo:hi],v[:,:,lo:hi],True,scale)
            past,pse = flash(query,k[:,:,:lo],v[:,:,:lo],False,scale)
            if lse.shape!=local.shape[:-1] or pse.shape!=past.shape[:-1]:
                raise ValueError("incorrect flash partitions")
            ratio = (pse.float()-lse.float()).sigmoid()[...,None]
            out = (local.float()+ratio*(past.float()-local.float())).to(q.dtype)
        parts.append(out)
    if cursor!=q.shape[2]:
        raise ValueError("misaligned active queries")
    return torch.cat(parts,2) if len(parts)>1 else parts[0]


def kernel_check(device):
    generator=torch.Generator().manual_seed(80001)
    q,k,v=[torch.randn((1,4,384,128),generator=generator).to(device,torch.bfloat16) for _ in range(3)]
    runs=[(0,64),(128,192),(256,384)]
    rows=torch.cat([torch.arange(a,b,device=device) for a,b in runs])
    query=q.index_select(2,rows)
    scale=128**-.5
    scores=(query.float()@k.float().transpose(-1,-2))*scale
    scores.masked_fill_(torch.arange(384,device=device)>rows[:,None],-torch.inf)
    truth=scores.softmax(-1)@v.float()
    checks={}
    for backend in ("aligned","split"):
        try:
            diff=active_attention(query,k,v,runs,scale,backend).float()-truth
            error=float(diff.norm()/truth.norm())
            maximum=float(diff.abs().max())
            checks[backend]=dict(relative=error,max_abs=maximum)
            if error<=.012 and maximum<=.025:
                return backend,checks
        except (RuntimeError,NotImplementedError,ValueError) as exc:
            checks[backend]=dict(error=str(exc).splitlines()[0][:250])
    return None, checks


class SparseBuild:
    def __init__(self,backend,device,fixed_blocks=None):
        self.backend,self.device=backend,device
        self.fixed_blocks=fixed_blocks
        self.last={}

    def __call__(self,model,source,ids,capacity,arm):
        self.last={}
        if arm in ("native","three","two"):
            return native_build(model,source,ids,capacity,arm)
        if arm not in ("all","recent","mass","change_rows","change_blocks","preset"):
            raise ValueError("unknown refresh selector")
        n=len(ids)
        if arm=="preset":
            blocks=self.fixed_blocks
            if (not blocks or blocks!=sorted(set(blocks)) or n%BLOCK or
                    blocks[0]!=0 or blocks[-1]!=n//BLOCK-1):
                raise ValueError("fixed blocks must be ordered and include the prompt boundaries")
        bank=SharedPromptBank(n,capacity,prompt_sources("three"))
        score=torch.zeros(n//BLOCK,device=ids.device)
        positions=torch.linspace(n-2048,n-2,16,device=ids.device).round().long() if arm=="mass" else None
        columns=torch.arange(n,device=ids.device)
        events=[]
        calls=0
        def early(module,q,k,v,mask,scaling,**kwargs):
            nonlocal calls
            depth,l=divmod(calls,24)
            calls+=1
            if l!=module.layer_idx:
                raise ValueError("different prefill layer order")
            bank.store(depth,l,k,v)
            if arm=="mass" and depth==1 and l in LAYERS:
                start,end=(torch.musa.Event(enable_timing=True) for _ in range(2))
                start.record()
                query=q[0,:,positions].contiguous()
                logits=(query@k[0].transpose(1,2)).float()*scaling
                logits.masked_fill_(columns>positions[:,None],-torch.inf)
                weights=(logits-logits.logsumexp(-1,keepdim=True)).exp()
                # Same summation and rounding order as the E079 comparison.
                mass=weights.reshape(q.shape[1],len(positions),n//BLOCK,BLOCK).transpose(1,2).sum(-1)
                score.add_(mass.mean((0,2)))
                end.record()
                events.append((start,end))
            return fused(module,q,k,v,mask,scaling,**kwargs)

        with patch.object(source,"eager_attention_forward",early):
            states=two_prompt_states(model,ids,columns)
        if calls!=48:
            raise ValueError("incomplete dense prefix")
        if arm in ("change_blocks","change_rows"):
            start,end=(torch.musa.Event(enable_timing=True) for _ in range(2))
            start.record()
            selected=select_changes(states[-2],states[-1],arm=="change_rows")
            end.record()
            events.append((start,end))
            if arm=="change_rows":
                rows=selected
                row_ids=rows.tolist()
                runs=segments(row_ids,1)
            else:
                blocks=selected.tolist()
        elif arm=="all":
            blocks=list(range(n//BLOCK))
        elif arm=="recent":
            blocks=[0,*range(n//BLOCK-(KEEP//BLOCK-1),n//BLOCK)]
        elif arm=="mass":
            choice=(score[1:-1].topk(KEEP//BLOCK-2).indices+1).sort().values.tolist()
            blocks=[0,*choice,n//BLOCK-1]
        if arm!="change_rows":
            runs=segments(blocks,BLOCK)
            rows=torch.cat([columns[lo:hi] for lo,hi in runs])
        h=states[-1].index_select(1,rows)
        del states
        rot=model.model.rotary_emb(h,rows[None])
        sync(self.device)
        tick=perf_counter()
        def write(l,k,v):
            return bank.store_refresh(l,rows,k,v)
        def update(module,q,k,v,mask,scaling,**kwargs):
            mk,mv=write(module.layer_idx,k,v)
            out=active_attention(q,mk,mv,runs,scaling,self.backend)
            return out.transpose(1,2).contiguous(),None
        with patch.object(source,"eager_attention_forward",update):
            for l,layer in enumerate(model.model.layers):
                if l==23:
                    write(l,*projected_pair(layer,h,rot,source))
                else:
                    h=layer(h,attention_mask=None,position_ids=rows[None],cache_position=rows,
                            position_embeddings=rot,current_ut=2)
        sync(self.device)
        self.last=dict(runs=len(runs),active=len(rows),sparse_stage_s=perf_counter()-tick,
                       ranking_device_s=sum(a.elapsed_time(b) for a,b in events)/1000)
        if arm=="change_rows":
            self.last["row_ids"]=row_ids
        else:
            self.last["block_ids"]=blocks
        return bank,None


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    controls=read(args.reference)
    row_ref=read(args.ranking)
    if not (row_ref[0]["revision"]==controls[0]["revision"]==REV) or row_ref[0]["keep"]!=KEEP:
        raise ValueError("different checkpoint or refresh budget")
    docs={r["name"]:r for r in controls if r["kind"]=="document"}
    prior={(r["i"],r["arm"]):r for r in controls if r["kind"]=="arm"}
    chosen={r["i"]:r["indices"] for r in row_ref if r["kind"]=="ranking"}
    n=controls[0]["prefix"]
    previous=[json.loads(line) for line in args.partial.read_text().splitlines()] if args.partial else []
    recovered={r["arm"]:r for r in previous if r["kind"]=="arm" and r["i"]==0}
    if previous and (previous[0]["revision"]!=REV or previous[0]["prefix"]!=n or
                     list(recovered)!=["native","two","three"] or previous[2]["max_abs"]>.02
                     or previous[-1]["kind"]!="arm" or args.charged_s<=0):
        raise ValueError("unexpected partial run")
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,prefix=n,keep=KEEP,device=torch.musa.get_device_name(),torch=str(torch.__version__))
        backend,checks=(previous[1]["backend"],previous[1]["checks"]) if previous else kernel_check(args.device)
        emit(kind="kernel",backend=backend,checks=checks)
        if backend is None:
            emit(kind="complete",seconds=perf_counter()-start,reason="causal kernel check")
            return
        model,tok,source=load_ouro(args.ouro,args.device)
        sparse=SparseBuild(backend,args.device)
        schedule=("native","two","three","recent","mass")
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            doc=docs[name]
            if (offset,digest(cpu),cpu[n:].tolist())!=(doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different prompt")
            ids=cpu.to(args.device)
            if not i and previous:
                if previous[3]["token_sha256"]!=digest(cpu) or previous[3]["labels"]!=cpu[n:].tolist():
                    raise ValueError("partial request differs")
                emit(**previous[2])
                emit(kind="recovery",charged_s=args.charged_s,previous=args.partial.name,reason="integer topk for recent rows")
            elif not i:
                full,_=native_build(model,source,ids[:512],576,"three")
                same,_=sparse(model,source,ids[:512],576,"all")
                diff=max(float((x[:,:,:512]-y[:,:,:512]).abs().max()) for pair,ref in zip(
                    full.buffers[48:72],same.buffers[48:72],strict=True) for x,y in zip(pair,ref,strict=True))
                del full,same
                emit(kind="all_rows",max_abs=diff)
                if diff>.02:
                    emit(kind="complete",seconds=perf_counter()-start,reason="all-row equivalence")
                    return
            tick=perf_counter()
            emit(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"],arms=schedule)
            metrics,times={},{}
            with patch.object(recurrent_prefill,"build",sparse):
                for a in schedule:
                    if not i and a in recovered:
                        row=recovered[a]
                        if a=="native":
                            teacher,validation=run_request(model,source,ids,n,a,args.device)
                            replay=quality(teacher,teacher,cpu[n:])
                            if max(abs(x-y) for x,y in zip(replay["nll"],row["nll"],strict=True))>.001:
                                raise ValueError("teacher reconstruction differs")
                            emit(kind="teacher_replay",i=i,total_s=validation["total_s"])
                        emit(**row,reused=True)
                        metrics[a],times[a]=row,row["total_s"]
                        continue
                    results,timing=run_request(model,source,ids,n,a,args.device)
                    if a=="native":
                        teacher=results
                    m=quality(results,teacher,cpu[n:])
                    metrics[a],times[a]=m,timing["total_s"]
                    emit(kind="arm",i=i,arm=a,**m,**timing,refresh=sparse.last)
                    if a in ("recent","mass"):
                        if sparse.last["block_ids"]!=chosen[i][a]:
                            raise ValueError("different online row selection")
                    else:
                        old=prior[i,a]
                        if abs(old["kl"]-m["kl"])>.001 or max(abs(x-y) for x,y in zip(
                                old["nll"],m["nll"],strict=True))>.02:
                            raise ValueError("original request comparison diverged")
                    print(i,a,round(m["kl"],5),round(m["nll_excess"],4),round(times[a],3),flush=True)
            elapsed=perf_counter()-tick
            panel_time=sum(times.values())
            emit(kind="document_complete",i=i,seconds=elapsed,panel_s=panel_time)
            if not i:
                skip=metrics["mass"]["kl"]>.04 and times["mass"]>min(times["three"]/1.1,times["native"]/1.3)
                schedule=("native","mass","three","two") if skip else ("native","mass","three","two","recent")
                duration=panel_time if previous else elapsed
                emit(kind="decision",second=schedule,stop=duration>112)
                if duration>112:
                    break
        emit(kind="complete",seconds=perf_counter()-start+args.charged_s,recovery_charge_s=args.charged_s)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","ranking","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--partial",type=Path)
    p.add_argument("--charged-s",type=float,default=0.)
    main(p.parse_args())
