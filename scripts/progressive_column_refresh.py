"""Refresh selected input coordinates of the exact refinement of a shared four-bit matrix."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr
import torch
import torch.nn.functional as F

from depth_bank_readouts import scores
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from middle_entry import initialize
from midpoint_response import token_digest
from return_head import coda
from weight_span import GROUP, normal_codebook


DEPTHS=(4,6,8,10,12,14,16,20,24,28,32)
ENDPOINTS=(12,16)
METHODS=("event","magnitude","anchor","cyclic","burst")


def nested_centers():
    positive=np.asarray(normal_codebook(4))
    fine=np.r_[-positive[::-1],positive]
    edges=np.r_[-np.inf,(fine[:-1]+fine[1:])*.5,np.inf]
    prob=np.diff(ndtr(edges)).reshape(4,4)
    return (prob*fine.reshape(4,4)).sum(1)/prob.sum(1)


def pack2(flat):
    v=np.asarray(flat,dtype=np.uint8).ravel()
    return v[::4]|(v[1::4]<<2)|(v[2::4]<<4)|(v[3::4]<<6)


def audit_packing(codes):
    m,n=codes.shape
    high=pack2(codes>>2)
    low=pack2((codes&3).T)
    # Only the selected column packets of the fine plane are used here.
    selected=np.arange(0,n,4)
    small=low.reshape(n,m//4)[selected]
    unroll=lambda x:((x[:,None]>>np.array([0,2,4,6],dtype=np.uint8))&3).ravel()
    top=unroll(high).reshape(m,n)
    bottom=unroll(small.ravel()).reshape(len(selected),m).T
    if not np.array_equal((top[:,selected]<<2)|bottom,codes[:,selected]):
        raise ValueError("four-bit refinement did not reconstruct selected columns")
    return dict(shape=[m,n],high_hex=high.tobytes().hex(),low_hex=low.tobytes().hex(),
                sha256=sha256(codes.tobytes()).hexdigest(),selected=selected.tolist(),
                bytes_read=len(high)+small.size)


class Refinement:
    def __init__(self,module,name,coarse_levels):
        self.module,self.name=module,name
        self.m,self.n=module.weight.shape
        device=module.weight.device
        to=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
        levels={b:to(normal_codebook(b)) for b in (2,3,4)}
        centers=to(coarse_levels)
        self.banks={k:torch.empty_like(module.weight) for k in ("q2","q3","q4","coarse","residual")}
        norms=torch.zeros(self.n,dtype=torch.float32,device=device)
        groups=(self.n+GROUP-1)//GROUP
        self.groups=self.m*groups
        for start in range(0,self.m,256):
            w=module.weight[start:start+256]
            pad=F.pad(w.float(),(0,groups*GROUP-self.n)).reshape(len(w),groups,GROUP)
            ss=pad.square().sum(-1,keepdim=True)
            ss[:,:-1]/=GROUP
            ss[:,-1]/=self.n-(groups-1)*GROUP
            scale=ss.sqrt().half().float().clamp_min(1e-12)
            raw=pad/scale
            sl=slice(start,start+len(w))
            for b,book in levels.items():
                ix=torch.bucketize(raw.abs(),(book[:-1]+book[1:])*.5,right=True)
                val=torch.where(raw<0,-book[ix],book[ix])
                self.banks[f"q{b}"][sl]=(val*scale).reshape(len(w),-1)[:,:self.n].to(w.dtype)
                if b==4:
                    code=torch.where(raw<0,7-ix,8+ix)
                    self.banks["coarse"][sl]=(centers[code>>2]*scale).reshape(len(w),-1)[:,:self.n].to(w.dtype)
                    if start==0:
                        self.sample=audit_packing(code[:8,0,:32].cpu().numpy().astype(np.uint8))
            delta=(self.banks["q4"][sl].float()-self.banks["coarse"][sl].float()).to(w.dtype)
            self.banks["residual"][sl]=delta
            norms+=delta.float().square().sum(0)
        self.norm=(norms.sqrt()/norms.sqrt().mean()).half().float()
        self.reset("q4",4,False)

    def reset(self,mode,divisor,audit):
        self.mode,self.divisor,self.audit=mode,divisor,audit
        self.depth=0
        self.z=self.r=None
        self.checks={}

    def __call__(self,x):
        if self.mode in self.banks:
            return F.linear(x,self.banks[self.mode])
        current=F.linear(x,self.banks["coarse"]).float()
        if self.depth==1 or (self.mode=="burst" and (self.depth-1)%self.divisor==0):
            exact=F.linear(x,self.banks["q4"])
            self.r=exact.float()-current
            self.z=x.clone()
            return exact
        if self.mode=="burst":
            return (current+self.r).to(x.dtype)
        magnitude=self.mode=="magnitude"
        innovation=x.float() if magnitude else x.float()-self.z.float()
        k=self.n//self.divisor
        if self.mode=="cyclic":
            start=((self.depth-2)%self.divisor)*k
            mask=torch.zeros(self.n,dtype=torch.bool,device=x.device)
            mask[start:start+k]=True
        else:
            key=innovation.abs()*self.norm
            idx=key.topk(k,dim=-1,sorted=False).indices
            mask=torch.zeros_like(x,dtype=torch.bool).scatter_(-1,idx,True)
        used=innovation.masked_fill(~mask,0)
        update=F.linear(used.to(x.dtype),self.banks["residual"]).float()
        if magnitude:
            correction=update
        else:
            correction=self.r+update
            if self.mode in ("event","cyclic"):
                self.r=correction
                self.z=torch.where(mask,x,self.z)
        if self.audit and self.depth in ENDPOINTS:
            weighted=(innovation*self.norm).square()
            explained=(weighted.masked_fill(~mask,0).sum(-1)/weighted.sum(-1).clamp_min(1e-24)).mean()
            z=used if magnitude else self.z if self.mode in ("event","cyclic") else torch.where(mask,x,self.z)
            direct=F.linear(z[:,37:38].to(x.dtype),self.banks["residual"]).float()
            computed=correction[:,37:38]
            self.checks[self.depth]=dict(covered=float(explained),relative_residual=float((direct-computed).norm()/direct.norm().clamp_min(1e-12)),
                                         relative_output=float((direct-computed).norm()/(direct+current[:,37:38]).norm().clamp_min(1e-12)))
        return (current+correction).to(x.dtype)


@torch.inference_mode()
def run(args):
    begin=perf_counter()
    ref=read(args.reference)
    if ref[-1]["kind"]!="complete" or ref[0]["test_sha256"]!=digest(args.assets/"test.parquet"):
        raise ValueError("model/corpus panel changed")
    docs=[r for r in ref if r["kind"]=="document" and r["corpus"]!="train" and r["i"]>=4]
    if len(docs)!=8:
        raise ValueError("incorrect independent panel")
    model,_=load_model(args.assets/"huginn","musa")
    coarse=nested_centers()
    layers=[]
    for i,block in enumerate(model.transformer.core_block):
        for name,module in (("qkv",block.attn.Wqkv),("attention_output",block.attn.proj),("gate_value",block.mlp.fc),("mlp_output",block.mlp.proj)):
            layers.append(Refinement(module,f"{i}_{name}",coarse))
    with args.output.open("x",buffering=1) as out:
        def emit(**v):
            out.write(json.dumps(v,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=ref[0]["revision"],wiki_revision=ref[0]["wiki_revision"],
             reference_sha256=digest(args.reference),protocol_sha256=digest(args.protocol),script_sha256=digest(Path(__file__)),
             layers=[dict(name=v.name,m=v.m,n=v.n,groups=v.groups,sample=v.sample) for v in layers],
             group=GROUP,coarse_centers=coarse.tolist(),adapter_bytes=model.transformer.adapter.weight.numel()*2,
             torch=str(torch.__version__),device=torch.musa.get_device_name(),prepare_seconds=perf_counter()-begin)
        for row in docs:
            ids=torch.tensor(row["tokens"])
            if token_digest(ids)!=row["token_sha256"]:
                raise ValueError("token identity changed")
            e,origin,freq=initialize(model,ids,row["seed"],"musa")
            labels=ids[1:].to(e.device)
            h=origin
            native={}
            for d in range(1,33):
                h=step(model,h,e,freq,d)
                if d in DEPTHS:
                    native[d]=coda(model,h,freq)[0]
            teacher=native[32].log_softmax(-1)
            quality={f"bf16_{d}":scores(v,teacher,labels) for d,v in native.items()}
            if quality["bf16_8"]["chosen"]!=row["native"]["native8"]["chosen"]:
                raise ValueError("native eight-step replay changed")
            checks={}
            q4_first=None
            with ExitStack() as hooks:
                for layer in layers:
                    hooks.enter_context(patch.object(layer.module,"forward",layer))
                fixed=("q4","q2","q3","coarse")
                cases=[(n,1,DEPTHS) for n in fixed]+[(n,div,ENDPOINTS) for div in (4,2) for n in METHODS]
                for name,div,depths in cases:
                    tag=name if name in fixed else name+str(100//div)
                    for layer in layers:
                        layer.reset(name,div,row["i"]==4 and name not in fixed)
                    h=origin
                    for d in range(1,max(depths)+1):
                        for layer in layers:
                            layer.depth=d
                        h=step(model,h,e,freq,d)
                        if d==1:
                            if name=="q4":
                                q4_first=h
                            if name not in fixed and not torch.equal(h,q4_first):
                                raise ValueError("full first refinement does not restore ordinary four bits")
                        if d in depths:
                            quality[f"{tag}_{d}"]=scores(coda(model,h,freq)[0],teacher,labels)
                    if row["i"]==4 and name not in fixed and name!="burst":
                        checks[tag]={v.name:v.checks for v in layers}
            emit(kind="document",corpus=row["corpus"],index=row["index"],i=row["i"],seed=row["seed"],
                 token_sha256=row["token_sha256"],metrics=quality,checks=checks)
        sync("musa")
        if out.tell()>3*2**20:
            raise ValueError("archive budget exceeded")
        emit(kind="complete",documents=len(docs),positions=512,seconds=perf_counter()-begin)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("assets","reference","protocol","output"):
        p.add_argument(f,type=Path)
    run(p.parse_args())
