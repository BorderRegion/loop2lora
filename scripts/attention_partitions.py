"""Test cross-loop reuse of the attention mass and value for unvisited prompt positions."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from request_budget import fused


def combine(a, b):
    la, va = a
    lb, vb = b
    z = torch.logaddexp(la,lb)
    return z, (la-z).exp()[...,None]*va + (lb-z).exp()[...,None]*vb


class Geometry:
    def __init__(self,n,device):
        self.rows=torch.linspace(4097,n-1,32,device=device).round().long()
        columns=torch.arange(n,device=device)[None]
        past=columns<=self.rows[:,None]
        self.local=past & ((columns<16) | (columns>=self.rows[:,None]//256*256))
        self.far=past & ~self.local
        self.probes=self.far & ((columns//8)%16==8)
        self.count=self.probes[:,::8].sum(-1)
        self.largest=int(self.count.max())
        self.scale=(self.far.sum(-1)/self.probes.sum(-1)).log()
        if int(self.count.min())<1 or not torch.equal(8*self.count,self.probes.sum(-1)):
            raise ValueError("incomplete probe blocks")

    def top(self,p):
        blocks=p.unflatten(-1,(-1,8)).sum(-1).masked_fill(~self.far[:,::8],-torch.inf)
        return blocks.topk(self.largest,dim=-1,sorted=True).indices

    def mask(self,index):
        selected=torch.zeros((*index.shape[:2],self.far.shape[-1]//8),dtype=torch.bool,device=index.device)
        valid=torch.arange(self.largest,device=index.device)[None,:]<self.count[:,None]
        selected.scatter_(-1,index,valid[None].expand_as(index))
        if (selected.sum(-1)!=self.count).any() or (selected & ~self.far[:,::8]).any():
            raise ValueError("retrieved blocks changed budget or crossed the local/causal boundary")
        return selected.repeat_interleave(8,dim=-1)


def region(scores,values,mask):
    selected=scores.masked_fill(~mask,-torch.inf)
    return selected.logsumexp(-1), selected.softmax(-1) @ values


def candidates(old, current, local, scale):
    old_sample,old_rest=old
    sample,rest=current
    visited=combine(local,sample)
    ratio=sample[0]-old_sample[0]
    estimated_log=old_rest[0]+ratio
    rows={
        "sparse":visited[1],
        "replace":combine(visited,old_rest)[1],
        "ratio":combine(visited,(estimated_log,old_rest[1]))[1],
        "value_delta":combine(visited,(estimated_log,old_rest[1]+sample[1]-old_sample[1]))[1],
        "true_mass":combine(visited,(rest[0],old_rest[1]))[1],
        "true_value":combine(visited,(estimated_log,rest[1]))[1],
        "reconstructed":combine(visited,rest)[1],
    }
    if scale is not None:
        rows["weighted"]=combine(local,(sample[0]+scale,sample[1]))[1]
    return rows


class Capture:
    checks=("native","uniform_reconstructed","previous_top_reconstructed")

    def __init__(self,model,geom,write,book):
        self.model,self.geom,self.write,self.book=model,geom,write,book
        self.calls=0
        self.previous={}
        self.pending=None
        self.records=0

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        output=fused(module,q,k,v,mask,scaling,**kwargs)
        depth,l=divmod(self.calls,24)
        self.calls+=1
        if module.layer_idx!=l or self.pending is not None:
            raise ValueError("missed attention residual hook")
        g=self.geom
        raw=((q[:,:,g.rows]@k.transpose(-1,-2))*scaling)[0].float()
        raw.masked_fill_(~(g.local|g.far),-torch.inf)
        logz=raw.logsumexp(-1)
        p=raw.softmax(-1)
        values=v[0].float()
        local=region(raw,values,g.local)
        def split(selected):
            return region(raw,values,selected),region(raw,values,g.far & ~selected)
        uniform=split(g.probes)
        full=output[0][0,g.rows].transpose(0,1).float()
        pending={}
        if depth:
            old=self.previous[l]
            matched=split(g.mask(old["index"]))
            pending.update(previous=old["full"],local=local[1],native=full)
            for support,before,after,scale in (("uniform",old["uniform"],uniform,g.scale),
                                                ("previous_top",old["top"],matched,None)):
                for name,item in candidates(before,after,local,scale).items():
                    pending[support+"_"+name]=item
                restored=combine(combine(local,after[0]),after[1])[0]
                if float((restored-logz).abs().max())>1e-4:
                    raise ValueError("partition masses do not sum to original normalizer")
        if depth<2:
            index=g.top(p)
            self.previous[l]=dict(index=index,top=split(g.mask(index)),uniform=uniform,full=full)
        self.pending=(depth,l,pending)
        return output

    def residual(self,layer):
        def observe(module,inputs,output):
            depth,l,raw=self.pending
            self.pending=None
            if l!=layer:
                raise ValueError("wrong physical attention output")
            if not depth:
                return
            native=output[0,self.geom.rows].float()
            names=list(raw)
            tensor=torch.stack([raw[n].transpose(0,1).reshape(len(self.geom.rows),-1) for n in names])
            mod=self.model.model.layers[l]
            # Calling forward directly uses the actual norm while avoiding re-entry into this hook.
            after=mod.input_layernorm_2.forward(mod.self_attn.o_proj(tensor.to(output.dtype))).float()
            energy=native.square().sum(-1)
            errors=(after-native[None]).square().sum(-1)
            dense=max(float(errors[names.index(k)].sum()/energy.sum()) for k in self.checks)
            if not torch.isfinite(errors).all() or dense>=.001:
                raise ValueError(f"exact partition failed against true additive output: {dense}")
            self.write(kind="layer",i=self.book,depth=depth+1,layer=l,native_squared=energy.tolist(),
                       sse={n:e.tolist() for n,e in zip(names,errors,strict=True)},max_dense_relative=dense)
            self.records+=1
        return observe


@torch.inference_mode()
def main(args,capture_class=Capture,first_limit=65):
    start=perf_counter()
    torch.set_num_threads(8)
    ref=read(args.reference)
    if ref[0]["revision"]!=REV:
        raise ValueError("wrong model")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    model,tok,source=load_ouro(args.ouro,args.device)
    n=ref[0]["prefix"]
    geom=Geometry(n,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=n,positions=geom.rows.tolist(),
              local_words=geom.local.sum(-1).tolist(),remote_words=geom.probes.sum(-1).tolist())
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            if docs[name]["token_sha256"]!=digest(cpu) or docs[name]["char_offset"]!=offset:
                raise ValueError("different long context")
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset)
            capture=capture_class(model,geom,write,i)
            handles=[layer.input_layernorm_2.register_forward_hook(capture.residual(l)) for l,layer in enumerate(model.model.layers)]
            try:
                with patch.object(model.model,"total_ut_steps",3),patch.object(source,"eager_attention_forward",capture):
                    _,states,_=model.model(input_ids=cpu[:n].to(args.device)[None],attention_mask={"full_attention":None},use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            if capture.calls!=72 or capture.records!=48 or capture.pending is not None:
                raise ValueError("partial recurrent trace")
            torch.musa.synchronize()
            elapsed=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed,records=capture.records)
            print(i,round(elapsed,2),flush=True)
            del capture,states
            torch.musa.empty_cache()
            if i==0 and elapsed>first_limit:
                write(kind="gate",reason=f"first book exceeded {first_limit} seconds")
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
