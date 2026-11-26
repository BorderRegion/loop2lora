"""Fuse address translation, nibble decode and residual addition for the E106 baseline."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import transformers
import triton
import triton.language as tl

import recurrent_prefill
from core_depth_report import read
from huginn_runtime import sync
from layer_history import REV, digest
from ouro_frontier import load_ouro
from packed_third import PackedReader, PackedThird
from prefill_dependencies import source_ids
from recurrent_prefill import SharedPromptBank, prompt_sources, run_request


@triton.jit
def unpack_component(base, code, scale, h, phys, coded, valid, ch, base_len, prefix, D:tl.constexpr):
    original=tl.load(base+(h*base_len+phys[:,None])*D+ch[None,:],mask=valid[:,None],other=0)
    group_row=h*prefix+coded[:,None]
    packed=tl.load(code+group_row*(D//2)+ch[None,:]//2,mask=valid[:,None],other=0)
    unit=tl.load(scale+group_row*(D//64)+ch[None,:]//64,mask=valid[:,None],other=0)
    signed=((packed.to(tl.int32) >> ((ch[None,:]%2)*4)) & 15)-8
    return original.to(tl.float32)+unit.to(tl.float32)*signed.to(tl.float32)


@triton.jit
def gather_pair(k, v, kc, vc, ks, vs, ids, out, width, index_head, index_word,
                base_len, prefix, cut, offset, heads, D:tl.constexpr, ROWS:tl.constexpr):
    h=tl.program_id(1)
    tile=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    valid=tile<width
    word=tl.load(ids+h*index_head+tile*index_word,mask=valid,other=0).to(tl.int32)
    phys=word+tl.where(word>=cut,offset,0)
    coded=tl.minimum(word,cut)
    ch=tl.arange(0,D)
    key=unpack_component(k,kc,ks,h,phys,coded,valid,ch,base_len,prefix,D)
    value=unpack_component(v,vc,vs,h,phys,coded,valid,ch,base_len,prefix,D)
    each=(h*width+tile[:,None])*D+ch[None,:]
    tl.store(out+each,key,mask=valid[:,None])
    tl.store(out+heads*width*D+each,value,mask=valid[:,None])


def fused(bank,slot,logical):
    k,v=bank.buffers[slot]
    (kc,ks),(vc,vs)=bank.residuals[slot%24]
    h,width=logical.shape
    d=k.shape[-1]
    if d!=128 or h!=k.shape[1] or not all(x.is_contiguous() for x in (k,v,kc,ks,vc,vs)):
        raise ValueError("unexpected physical cache geometry")
    out=k.new_empty((2,1,h,width,d))
    gather_pair[(triton.cdiv(width,16),h)](k,v,kc,vc,ks,vs,logical,out,width,*logical.stride(),
        k.shape[2],bank.prefix,bank.cut,bank.offsets[slot],h,D=d,ROWS=16,num_warps=4)
    return out[0],out[1]


class FusedThird(PackedThird):
    def selected_pair(self,slot,logical,heads):
        return fused(self,slot,logical)

    def update(self,key,value,layer_idx,cache_kwargs):
        pair=SharedPromptBank.update(self,key,value,layer_idx,cache_kwargs)
        if layer_idx>=48 and self.pos==self.cut:
            words=torch.arange(self.capacity,device=key.device).expand(key.shape[1],-1)
            return fused(self,layer_idx,words)
        return pair


def micro(device):
    n,capacity=32704,32768
    gen=torch.Generator().manual_seed(10701)
    bank=PackedThird(n,capacity,prompt_sources("three"))
    bank.pos=n+5
    for d in (1,2):
        x=[torch.randn(1,16,n,128,generator=gen,dtype=torch.bfloat16).to(device) for _ in (0,1)]
        bank.store(d,0,*x)
    # Distinct live suffixes at the two consumers.
    for p in range(n-1,n+6):
        bank.pos=p
        for slot in (48,72):
            y=x[0][:,:,:1].new_full((1,16,1,128),float(slot+p%4))
            SharedPromptBank.update(bank,y,-y,slot,{})
    heads=torch.arange(16,device=device)[:,None]
    rand=torch.rand((16,n//8-8),generator=gen)
    blocks=rand.topk(512,dim=-1).indices.sort(-1).values.to(device)+2
    remote=(blocks[:,:,None]*8+torch.arange(8,device=device)).flatten(1)
    near=torch.cat((torch.arange(16,device=device),torch.arange(n-16,n+6,device=device)))
    logical=torch.cat((near.expand(16,-1),remote),1)
    mask_ok=True
    for slot in (48,72):
        for indices in (logical,torch.arange(capacity,device=device).expand(16,-1)):
            a=bank.selected_pair(slot,indices,heads)
            b=fused(bank,slot,indices)
            mask_ok=mask_ok and all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
    physical=logical+(logical>=bank.cut)*bank.offsets[48]
    def plain():
        return tuple(x[0,heads,physical][None] for x in bank.buffers[48])
    methods={"bf16":plain,"eager":lambda:bank.selected_pair(48,logical,heads),"fused":lambda:fused(bank,48,logical)}
    samples={k:[] for k in methods}
    for order in (list(methods),list(reversed(methods))):
        for name in order:
            fn=methods[name]
            fn()
            trials=[]
            for _ in range(12):
                a,b=(torch.musa.Event(enable_timing=True) for _ in (0,1))
                a.record()
                fn()
                b.record()
                trials.append((a,b))
            sync(device)
            samples[name].extend(a.elapsed_time(b) for a,b in trials)
    times={k:median(v) for k,v in samples.items()}
    return dict(exact=mask_ok,width=logical.shape[1],device_ms=samples,median_ms=times,
                gate=mask_ok and times["eager"]>=3*times["fused"] and times["fused"]-times["bf16"]<=.5)


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    old=read(args.reference)
    if old[0]["revision"]!=REV or json.loads(args.panel.read_text())["seed"]!=76001:
        raise ValueError("different benchmark")
    docs={r["i"]:r for r in old if r["kind"]=="document"}
    prior=next(r for r in old if r["kind"]=="arm" and r["i"]==0 and r["arm"]=="packed")
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,torch=str(torch.__version__),triton=triton.__version__,transformers=transformers.__version__,
             device=torch.musa.get_device_name(),prefix=old[0]["prefix"],panel_sha256=old[0]["panel_sha256"],seed=76001)
        timing=micro(args.device)
        emit(kind="micro",**timing)
        print("micro",timing["exact"],timing["median_ms"],timing["gate"],flush=True)
        if not timing["gate"]:
            emit(kind="complete",seconds=perf_counter()-start,reason="micro gate")
            return
        model,tok,source=load_ouro(args.ouro,args.device)
        name,offset,cpu=next(source_ids(args,tok,count=1))
        n=old[0]["prefix"]
        doc=docs[0]
        if (name,offset,digest(cpu),cpu[n:].tolist())!=(doc["name"],doc["char_offset"],doc["token_sha256"],doc["labels"]):
            raise ValueError("different source text")
        emit(kind="document",name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"])
        ids=cpu.to(args.device)
        outputs={}
        for label,bank in (("eager",PackedThird),("fused",FusedThird)):
            with (patch.object(recurrent_prefill,"SharedPromptBank",bank),
                  patch.object(recurrent_prefill,"SharedPromptReader",PackedReader)):
                lp,t=run_request(model,source,ids,n,"three",args.device)
            outputs[label]=lp
            nll=-lp.gather(-1,cpu[n:,None]).flatten()
            emit(kind="arm",arm=label,**t,top=lp.argmax(-1).tolist(),nll=nll.tolist())
            print(label,round(t["total_s"],3),round(median(t["ms"][-56:]),3),flush=True)
            if label=="eager" and (lp.argmax(-1).tolist()!=prior["top"] or
               max(abs(a-b) for a,b in zip(nll.tolist(),prior["nll"],strict=True))>.02):
                emit(kind="complete",seconds=perf_counter()-start,reason="E106 control mismatch")
                return
        a,b=outputs["eager"],outputs["fused"]
        emit(kind="compare",max_logp=(a-b).abs().amax(-1).tolist(),kl=(a.exp()*(a-b)).sum(-1).tolist(),
             top_matches=int((a.argmax(-1)==b.argmax(-1)).sum()))
        emit(kind="complete",seconds=perf_counter()-start,reason=None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
