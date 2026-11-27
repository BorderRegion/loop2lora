"""Simulate two three-bit views of one four-bit recurrent weight, with their own causal histories."""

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


DEPTHS=(8,10,12,14,16,20,24,28,32)
TARGETS=(12,16)


def books():
    positive=normal_codebook(4)
    centers=np.array([-x for x in positive[::-1]]+positive)
    edges=np.r_[-np.inf,(centers[:-1]+centers[1:])*.5,np.inf]
    mass=np.diff(ndtr(edges))
    signs=np.array([[1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]],dtype=float)
    first,second=[],[]
    for c in range(4):
        sl=slice(4*c,4*c+4)
        weight=np.sqrt(mass[sl])
        mu,a,b=np.linalg.lstsq(signs*weight[:,None],centers[sl]*weight,rcond=None)[0]
        first.extend([mu-2*a,mu+2*a])
        second.extend([mu-2*b,mu+2*b])
    first,second=np.array(first),np.array(second)
    index=np.arange(16)
    mid=(first[index//2]+second[2*(index//4)+index%2])*.5
    if np.any(np.diff(mid)<=0):
        raise ValueError("four-bit additive product cells are not ordered")
    return first,second,mid


def pack_check(codes,a,b,mid):
    codes=np.asarray(codes,dtype=np.uint8)
    if len(codes)%8:
        raise ValueError("unaligned audit sample")
    c,i,j=codes>>2,(codes>>1)&1,codes&1
    packed=((c[::4])|(c[1::4]<<2)|(c[2::4]<<4)|(c[3::4]<<6)).astype(np.uint8)
    pi,pj=(np.packbits(v,bitorder="little") for v in (i,j))
    coarse=((packed[:,None]>>np.array([0,2,4,6],dtype=np.uint8))&3).ravel()
    hi=np.unpackbits(pi,bitorder="little")
    lo=np.unpackbits(pj,bitorder="little")
    if not np.array_equal((coarse<<2)|(hi<<1)|lo,codes):
        raise ValueError("bits did not round-trip")
    aa=a[2*coarse+hi]
    bb=b[2*coarse+lo]
    err=float(np.max(np.abs((aa+bb)*.5-mid[codes])))
    if err>1e-14 or 8*(len(packed)+len(pi))!=3*len(codes) or 8*sum(map(len,(packed,pi,pj)))!=4*len(codes):
        raise ValueError("stream cost or mean identity failed")
    return dict(count=len(codes),read_bytes=len(packed)+len(pi),stored_bytes=len(packed)+len(pi)+len(pj),
                max_codebook_error=err,planes_hex=[v.tobytes().hex() for v in (packed,pi,pj)],
                code_sha256=sha256(codes.tobytes()).hexdigest())


class QuantizedLayer:
    def __init__(self,mod,codebooks):
        self.module=mod
        self.which="q3"
        self.banks={k:torch.empty_like(mod.weight) for k in ("q3","q4","mean4","A","B")}
        a,b,mid=codebooks
        dev=mod.weight.device
        tensor=lambda values:torch.as_tensor(values,dtype=torch.float32,device=dev)
        aa,bb,mm=map(tensor,(a,b,mid))
        split=(mm[:-1]+mm[1:])*.5
        ordinary={name:tensor(normal_codebook(bits)) for name,bits in (("q3",3),("q4",4))}
        m,n=mod.weight.shape
        groups=(n+GROUP-1)//GROUP
        self.groups=m*groups
        self.count=m*n
        for l in range(0,m,256):
            w=mod.weight[l:l+256]
            pad=F.pad(w.float(),(0,groups*GROUP-n)).reshape(len(w),groups,GROUP)
            ss=pad.square().sum(-1,keepdim=True)
            ss[:,:-1]/=GROUP
            ss[:,-1]/=n-(groups-1)*GROUP
            scale=ss.sqrt().half().float().clamp_min(1e-12)
            u=pad/scale
            def store(name,values):
                self.banks[name][l:l+len(w)]=(values*scale).reshape(len(w),-1)[:,:n].to(w.dtype)
            for name,levels in ordinary.items():
                ix=torch.bucketize(u.abs(),(levels[:-1]+levels[1:])*.5,right=True)
                rounded=levels[ix]
                store(name,torch.where(u<0,-rounded,rounded))
            ix=torch.bucketize(u,split,right=True)
            store("mean4",mm[ix])
            store("A",aa[ix//2])
            store("B",bb[2*(ix//4)+ix%2])
            if l==0:
                self.sample=pack_check(ix[0,0].cpu().numpy(),a,b,mid)
                avg=(self.banks["A"][0,:GROUP].float()+self.banks["B"][0,:GROUP].float())*.5
                target=self.banks["mean4"][0,:GROUP].float()
                self.sample["bf16_mean_relative"]=float((avg-target).norm()/target.norm())

    def __call__(self,x):
        return F.linear(x,self.banks[self.which])


def phase(name,depth,target):
    if name=="grouped":
        return "A" if depth<=target//4 or depth>3*target//4 else "B"
    return name[(depth-1)%len(name)] if name in ("ABBA","BAAB","ABAB") else name


@torch.inference_mode()
def run(args):
    begin=perf_counter()
    ref=read(args.reference)
    if (ref[-1]["kind"]!="complete" or ref[0]["test_sha256"]!=digest(args.assets/"test.parquet")):
        raise ValueError("panel changed")
    docs=[r for r in ref if r["kind"]=="document" and r["corpus"]!="train" and r["i"]<4]
    if len(docs)!=8:
        raise ValueError("panel size changed")
    model,_=load_model(args.assets/"huginn","musa")
    codebooks=books()
    layers=[QuantizedLayer(module,codebooks) for block in model.transformer.core_block
            for module in (block.attn.Wqkv,block.attn.proj,block.mlp.fc,block.mlp.proj)]
    with args.output.open("x",buffering=1) as out:
        def emit(**v):
            out.write(json.dumps(v,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=ref[0]["revision"],wiki_revision=ref[0]["wiki_revision"],
             reference_sha256=digest(args.reference),protocol_sha256=digest(args.protocol),
             script_sha256=digest(Path(__file__)),group=GROUP,weights=sum(v.count for v in layers),
             groups=sum(v.groups for v in layers),adapter_bytes=model.transformer.adapter.weight.numel()*2,
             tables=[b.tolist() for b in codebooks],sampled_packing=[v.sample for v in layers],
             device=torch.musa.get_device_name(),torch=str(torch.__version__),prepare_seconds=perf_counter()-begin)
        for row in docs:
            ids=torch.tensor(row["tokens"])
            if token_digest(ids)!=row["token_sha256"]:
                raise ValueError("incorrect document tokens")
            e,o,freq=initialize(model,ids,row["seed"],"musa")
            labels=ids[1:].to(e.device)
            native={}
            h=o
            for depth in range(1,33):
                h=step(model,h,e,freq,depth)
                if depth in DEPTHS:
                    native[depth]=coda(model,h,freq)[0]
            teacher=native[32].log_softmax(-1)
            quality={f"bf16_{d}":scores(v,teacher,labels) for d,v in native.items()}
            if row["native"]["native8"]["chosen"]!=quality["bf16_8"]["chosen"]:
                raise ValueError("original BF16 eight-step choices changed")
            mean_lp={}
            with ExitStack() as stack:
                for layer in layers:
                    stack.enter_context(patch.object(layer.module,"forward",layer))
                cases=[(n,DEPTHS) for n in ("q3","q4","mean4")]+[(n,TARGETS) for n in ("ABBA","BAAB","ABAB")]
                cases.extend(("grouped",(n,)) for n in TARGETS)
                for name,checks in cases:
                    h=o
                    for d in range(1,max(checks)+1):
                        value=phase(name,d,max(checks))
                        for layer in layers:
                            layer.which=value
                        h=step(model,h,e,freq,d)
                        if d in checks:
                            v=coda(model,h,freq)[0]
                            values=scores(v,teacher,labels)
                            if d in TARGETS:
                                if name=="mean4":
                                    mean_lp[d]=v.log_softmax(-1)
                                if name not in ("q3","q4","mean4"):
                                    values["kl_to_mean4"]=(mean_lp[d].exp()*(mean_lp[d]-v.log_softmax(-1))).sum(-1).tolist()
                            quality[f"{name}_{d}"]=values
            emit(kind="document",index=row["index"],corpus=row["corpus"],i=row["i"],seed=row["seed"],
                 token_sha256=row["token_sha256"],metrics=quality)
        sync("musa")
        if out.tell()>2*2**20:
            raise ValueError("archive limit exceeded")
        emit(kind="complete",documents=8,positions=512,seconds=perf_counter()-begin)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("assets","reference","protocol","output"):
        p.add_argument(f,type=Path)
    run(p.parse_args())
