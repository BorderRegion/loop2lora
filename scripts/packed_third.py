"""Pay for a dense third prefill and store its residual in physical four-bit codes."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import transformers

import recurrent_prefill
from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from recurrent_prefill import SharedPromptBank, SharedPromptReader, prompt_sources, quality, run_request


GROUP = 64


def pack(base, target):
    delta = (target.float()-base.float()).unflatten(-1,(-1,GROUP))
    scale = (delta.abs().amax(-1)/7).to(torch.bfloat16)
    q = (delta/scale.float().clamp_min(1e-30)[...,None]).round().clamp(-7,7).flatten(-2)
    q = (q+8).to(torch.uint8)
    return q[...,::2] | (q[...,1::2] << 4),scale


def restore(base, codes, scale):
    q = torch.stack((codes & 15,codes >> 4),dim=-1).flatten(-2).float()-8
    delta = (q.unflatten(-1,(-1,GROUP))*scale.float()[...,None]).flatten(-2)
    return (base.float()+delta).to(base.dtype)


class PackedThird(SharedPromptBank):
    def __init__(self,prefix,capacity,sources):
        if sources!=prompt_sources("three"):
            raise ValueError("third residual requires three real prompt loops")
        super().__init__(prefix,capacity,prompt_sources("two"))
        self.residuals=[None]*24

    def store(self,depth,layer,key,value):
        if depth!=2:
            return super().store(depth,layer,key,value)
        if self.residuals[layer] is not None:
            raise ValueError("duplicate third-loop cache")
        result=[]
        for base,target in zip(self.buffers[24+layer],(key,value),strict=True):
            shape=(*target.shape[:2],self.prefix)
            codes=torch.empty((*shape,target.shape[-1]//2),dtype=torch.uint8,device=target.device)
            scales=target.new_empty((*shape,target.shape[-1]//GROUP),dtype=torch.bfloat16)
            for a in range(0,self.cut,2048):
                b=min(a+2048,self.cut)
                packed,scale=pack(base[:,:,a:b],target[:,:,a:b])
                codes[:,:,a:b].copy_(packed)
                scales[:,:,a:b].copy_(scale)
            # All suffix addresses share one zero-residual sentinel.
            codes[:,:,self.cut].fill_(0x88)
            scales[:,:,self.cut].zero_()
            result.append((codes,scales))
        self.residuals[layer]=result

    def update(self,key,value,layer_idx,cache_kwargs):
        pair=super().update(key,value,layer_idx,cache_kwargs)
        depth,layer=divmod(layer_idx,24)
        if depth<2 or self.pos!=self.cut:
            return pair
        full=[]
        for base,(codes,scales) in zip(pair,self.residuals[layer],strict=True):
            plane=base.clone()
            for a in range(0,self.cut,4096):
                b=min(a+4096,self.cut)
                plane[:,:,a:b].copy_(restore(base[:,:,a:b],codes[:,:,a:b],scales[:,:,a:b]))
            full.append(plane)
        return tuple(full)

    def selected_pair(self,slot,logical,heads):
        physical=logical+(logical>=self.cut)*self.offsets[slot]
        coded_rows=logical.clamp_max(self.cut)
        result=[]
        for base,(codes,scales) in zip(self.buffers[slot],self.residuals[slot%24],strict=True):
            result.append(restore(base[0,heads,physical],codes[0,heads,coded_rows],scales[0,heads,coded_rows])[None])
        return tuple(result)

    def payload_bytes(self):
        return sum(v.numel()*v.element_size() for pair in self.residuals for component in pair for v in component)

    def bytes(self):
        return super().bytes()+self.payload_bytes()


class PackedReader(SharedPromptReader):
    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        if self.count<48:
            return super().__call__(module,q,k,v,mask,scaling,dropout=dropout,**kwargs)
        slot=self.count
        self.count+=1
        if mask is not None or dropout or module.layer_idx!=slot%24:
            raise ValueError("invalid quantized read")
        keys,values=self.bank.selected_pair(slot,self.selected[slot%24],self.heads)
        scores=((q@keys.transpose(-1,-2))*scaling).float()
        out=scores.softmax(-1).to(values.dtype)@values
        return out.transpose(1,2).contiguous(),None


def check(device):
    # A known nibble pair simultaneously exercises signed values and channel order.
    base=torch.zeros(1,1,3,128,dtype=torch.bfloat16,device=device)
    target=base.clone()
    target[...,::2]=-7
    target[...,1::2]=3
    target[:,:,2]=0
    codes,scale=pack(base,target)
    if not bool((codes[:,:,:2]==0xb1).all()) or not torch.equal(restore(base,codes,scale),target):
        raise ValueError("signed nibble packing or zero scale mismatch")
    n,cap=16,21
    bank=PackedThird(n,cap,prompt_sources("three"))
    gen=torch.Generator().manual_seed(10601)
    raw=[torch.randn(1,2,n,128,generator=gen).to(device,torch.bfloat16) for _ in range(3)]
    for d,source in enumerate(raw):
        for l in range(24):
            bank.store(d,l,source,-source)
    # Independent FP32 round-to-nearest calculation, without byte packing.
    delta=(raw[2].float()-raw[1].float()).reshape(1,2,n,2,64)
    unit=(delta.abs().amax(-1,keepdim=True)/7).bfloat16().float()
    rounded=(delta/unit.clamp_min(1e-30)).round().clamp(-7,7)*unit
    ground=(raw[1].float()+rounded.flatten(-2)).bfloat16()
    heads=torch.arange(2,device=device)[:,None]
    for pos in range(n-1,cap):
        bank.pos=pos
        for slot in range(96):
            d,l=divmod(slot,24)
            x=torch.full_like(raw[0][:,:,:1],2*d+(pos%4))
            a,b=bank.update(x,-x,slot,{})
            if d>=2:
                if pos==n-1 and (not torch.equal(a[:,:,:pos],ground[:,:,:pos]) or
                                  not torch.equal(b[:,:,:pos],-ground[:,:,:pos])):
                    raise ValueError("dense last-prompt replay mismatch")
                logical=torch.tensor([[pos,0,4,n-1],[3,pos,2,n-1]],device=device)
                truth=ground.new_empty((1,2,cap,128))
                truth[:,:,:n-1]=ground[:,:,:n-1]
                for j in range(n-1,pos+1):
                    truth[:,:,j].fill_(2*d+(j%4))
                expected=truth[0,heads,logical][None]
                k,v=bank.selected_pair(slot,logical,heads)
                if not torch.equal(k,expected) or not torch.equal(v,-expected):
                    raise ValueError("logical gather or independent BF16 suffix mismatch")
    codebytes=24*2*2*n*(128//2+128//GROUP*2)
    if bank.payload_bytes()!=codebytes:
        raise ValueError("packed tensor storage is inconsistent")


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    check("cpu")
    if args.check:
        print("all nibble values, logical reads, physical bytes and nonshared suffixes verified")
        return
    start=perf_counter()
    old=read(args.reference)
    if old[0]["revision"]!=REV or json.loads(args.panel.read_text())["seed"]!=76001:
        raise ValueError("different checkpoint or source panel")
    docs={r["i"]:r for r in old if r["kind"]=="document"}
    controls={(r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    n=old[0]["prefix"]
    reason=None
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,prefix=n,group=GROUP,torch=str(torch.__version__),seed=76001,
             transformers=transformers.__version__,device=torch.musa.get_device_name(),panel_sha256=old[0]["panel_sha256"])
        check(args.device)
        emit(kind="device_check",passed=True)
        model,tok,source=load_ouro(args.ouro,args.device)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=3)):
            tick=perf_counter()
            doc=docs[i]
            if (name,offset,digest(cpu),cpu[n:].tolist())!=(doc["name"],doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different source book")
            ids=cpu.to(args.device)
            emit(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"])
            teacher,timing=run_request(model,source,ids,n,"native",args.device)
            control=quality(teacher,teacher,cpu[n:])
            emit(kind="arm",i=i,arm="native",**timing,**control)
            old_teacher=controls[i,"native"]
            if (old_teacher["top"]!=control["top"] or
                    max(abs(a-b) for a,b in zip(old_teacher["nll"],control["nll"],strict=True))>.02):
                reason="native control mismatch"
                break
            with (patch.object(recurrent_prefill,"SharedPromptBank",PackedThird),
                  patch.object(recurrent_prefill,"SharedPromptReader",PackedReader)):
                lp,timing=run_request(model,source,ids,n,"three",args.device)
            m=quality(lp,teacher,cpu[n:])
            emit(kind="arm",i=i,arm="packed",**timing,**m)
            print(i,name,round(m["kl"],5),round(m["nll_excess"],4),round(timing["total_s"],3),timing["cache_bytes"],flush=True)
            elapsed=perf_counter()-tick
            if i==0 and (m["kl"]>.02 or m["nll_excess"]>.05 or timing["cache_bytes"]>1.02*controls[i,"mass"]["cache_bytes"]):
                reason="quality or capacity gate"
            if not reason and ((not i and elapsed>78) or (i==1 and perf_counter()-start>147)):
                reason="resource limit"
            emit(kind="document_complete",i=i,seconds=elapsed,reason=reason)
            if reason:
                break
        emit(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference"):
        p.add_argument(name,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--check",action="store_true")
    p.add_argument("--device",default="musa")
    main(p.parse_args())
