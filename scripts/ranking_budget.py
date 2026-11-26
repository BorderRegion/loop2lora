"""Time exact per-query remote block ranking on one real 32K prompt layer."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from request_budget import fused


@triton.jit
def block_scores(Q,K,Out,Start,Rows,Blocks,QH,QT,KH,KT,Scale:tl.constexpr,
                 BM:tl.constexpr,BN:tl.constexpr,D:tl.constexpr):
    row=tl.program_id(0)*BM+tl.arange(0,BM)
    col=tl.program_id(1)*BN+tl.arange(0,BN)
    dim=tl.arange(0,D)
    h=tl.program_id(2)
    q=tl.load(Q+h*QH+(Start+row[:,None])*QT+dim[None,:],mask=row[:,None]<Rows,other=0.)
    k=tl.load(K+h*KH+(16+col[:,None])*KT+dim[None,:],mask=col[:,None]<Blocks*8,other=0.)
    score=(tl.dot(q,tl.trans(k)).to(tl.bfloat16).to(tl.float32)*Scale).to(tl.bfloat16).to(tl.float32)
    groups=tl.reshape(score,(BM,BN//8,8))
    m=tl.max(groups,axis=2)
    lse=m+tl.log(tl.sum(tl.exp(groups-m[:,:,None]),axis=2))
    block=tl.program_id(1)*(BN//8)+tl.arange(0,BN//8)
    tl.store(Out+(h*Rows+row[:,None])*Blocks+block[None,:],lse,
             mask=(row[:,None]<Rows)&(block[None,:]<Blocks))


def scores(q,k,start,rows,scale):
    blocks=(start-16)//8
    result=torch.empty((q.shape[1],rows,blocks),dtype=torch.float32,device=q.device)
    block_scores[(triton.cdiv(rows,32),triton.cdiv(blocks*8,64),q.shape[1])](
        q,k,result,start,rows,blocks,q.stride(1),q.stride(2),k.stride(1),k.stride(2),scale,
        BM=32,BN=64,D=128,num_warps=4)
    return result


def count(start):
    return 2*(start//256)


def event():
    e=torch.musa.Event(enable_timing=True)
    e.record()
    return e


def original_layer(model,source,ids):
    saved={}
    def capture(module,q,k,v,mask,scaling,**kwargs):
        if module.layer_idx==6:
            saved.update(module=module,q=q,k=k,v=v,mask=mask,scaling=scaling)
        return fused(module,q,k,v,mask,scaling,**kwargs)
    with patch.object(model.model,"total_ut_steps",1),patch.object(source,"eager_attention_forward",capture):
        model.model(input_ids=ids[None],attention_mask={"full_attention":None},use_cache=False)
    if not saved or any(saved[t].stride(-1)!=1 or saved[t].shape[-1]!=128 for t in ("q","k")):
        raise ValueError("unexpected native attention layout")
    return saved


def compare(q,k,scale,start):
    rows=64
    actual=scores(q,k,start,rows,scale)
    ref=((q[:,:,start:start+rows]@k[:,:,16:start].transpose(-1,-2))*scale)[0].float()
    reference=ref.unflatten(-1,(-1,8)).logsumexp(-1)
    budget=count(start)
    truth=reference.topk(budget,dim=-1).indices
    selected=actual.topk(budget,dim=-1).indices
    bins=torch.zeros_like(reference,dtype=torch.bool)
    bins.scatter_(-1,truth,True)
    overlap=float(bins.gather(-1,selected).float().mean())
    a=reference.gather(-1,selected).logsumexp(-1)
    b=reference.gather(-1,truth).logsumexp(-1)
    retained=float((a-b).exp().mean())
    union={}
    for width in (8,32,64):
        groups=selected.reshape(selected.shape[0],rows//width,width*budget)
        occupied=torch.zeros((*groups.shape[:2],reference.shape[-1]),dtype=torch.bool,device=q.device)
        occupied.scatter_(-1,groups,True)
        union[width]=float(occupied.sum(-1).float().mean())/budget
    return dict(start=start,rows=rows,max_score_diff=float((actual-reference).abs().max()),
                selected_overlap=overlap,retained_mass_ratio=retained,union_per_query_support=union)


def rank(q,k,scale):
    stamps=[]
    indices=[]
    torch.musa.synchronize()
    start_time=perf_counter()
    for start in range(256,q.shape[-2],256):
        rows=min(256,q.shape[-2]-start)
        begin=event()
        values=scores(q,k,start,rows,scale)
        split=event()
        indices.append(values.topk(count(start),dim=-1,sorted=False).indices.short())
        stamps.append((begin,split,event()))
    torch.musa.synchronize()
    seconds=perf_counter()-start_time
    return dict(wall_s=seconds,scores_s=sum(a.elapsed_time(b) for a,b,c in stamps)/1000,
                selection_s=sum(b.elapsed_time(c) for a,b,c in stamps)/1000,
                compact_bytes=sum(x.numel()*x.element_size() for x in indices))


@torch.inference_mode()
def main(args):
    tick=perf_counter()
    torch.set_num_threads(8)
    model,tok,source=load_ouro(args.ouro,args.device)
    ref=read(args.reference)
    if ref[0]["revision"]!=REV:
        raise ValueError("different model")
    doc=next(r for r in ref if r["kind"]=="document")
    name,offset,cpu=next(source_ids(args,tok))
    if (name,offset,digest(cpu))!=(doc["name"],doc["char_offset"],doc["token_sha256"]):
        raise ValueError("different book")
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,name=name,token_sha256=digest(cpu),char_offset=offset,prefix=ref[0]["prefix"],
              layer=6,torch=str(torch.__version__),triton=triton.__version__)
        x=original_layer(model,source,cpu[:ref[0]["prefix"]].to(args.device))
        q,k,scale=x["q"],x["k"],x["scaling"]
        native=[]
        for _ in range(3):
            first=event()
            fused(**x)
            end=event()
            torch.musa.synchronize()
            native.append(first.elapsed_time(end)/1000)
        write(kind="native",seconds=native)
        for start in (4096,12288,20480,31744):
            data=compare(q,k,scale,start)
            write(kind="check",**data)
            if data["selected_overlap"]<.97 or data["retained_mass_ratio"]<.999:
                raise ValueError(f"ranking changed at {start}: {data}")
        for start in (4096,16384):
            scores(q,k,start,256,scale).topk(count(start),dim=-1,sorted=False)
        for _ in range(2):
            result=rank(q,k,scale)
            write(kind="rank",**result)
            print(result,flush=True)
        write(kind="complete",seconds=perf_counter()-tick)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
