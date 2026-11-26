"""Check long rectangular attention at matched Q/K/V and after all recurrent layers."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from core_depth_report import read
from layer_history import REV
from ouro_frontier import load_ouro
from packed_decisions import PackedRead, distribution_kl, packed, questions
from paired_retrieval import CAPACITY
from prompt_kv import last_prompt
from real_row_refresh import flash,native_build


POLICIES=("eager","fp32","flash","padded","sdpa")


def explicit(q,k,v,scale,mask=None):
    s=(q@k.transpose(-1,-2))*scale
    if mask is not None:
        s.masked_fill_(~mask,-torch.inf)
    return s.softmax(-1)@v,s.logsumexp(-1)


def merge(past,local):
    p,zp=past
    l,zl=local
    w=(zp-zl).sigmoid()[...,None]
    return l+w*(p-l)


def identity():
    gen=torch.Generator().manual_seed(90001)
    q,k,v=[torch.randn(1,2,n,8,dtype=torch.float64,generator=gen) for n in (7,34,34)]
    k[:,:,27] *= 6
    mask=torch.arange(34)<=torch.arange(27,34)[:,None]
    full,_=explicit(q,k,v,8**-.5,mask)
    a=explicit(q,k[:,:,:27],v[:,:,:27],8**-.5)
    b=explicit(q,k[:,:,27:],v[:,:,27:],8**-.5,mask[:,27:])
    error=float((merge(a,b)-full).abs().max())
    if error>1e-10:
        raise ValueError("incorrect causal partition")
    return error


def pieces(q,k,v,n,scale,pad):
    pastk,pastv=k[:,:,:n],v[:,:,:n]
    localk,localv=k[:,:,n:],v[:,:,n:]
    length=q.shape[2]
    if pad:
        width=(-length)%64
        q,localk,localv=[F.pad(x,(0,0,0,width)) for x in (q,localk,localv)]
    past=flash(q,pastk,pastv,False,scale)
    local=flash(q,localk,localv,True,scale)
    return [(x[:,:,:length].float(),z[:,:,:length].float()) for x,z in (past,local)]


def discrepancy(candidate,truth):
    d=candidate-truth
    return dict(relative=float(d.norm()/truth.norm().clamp_min(1e-8)),maximum=float(d.abs().max()))


class NumericRead(PackedRead):
    def __init__(self,layout,observations,policy):
        super().__init__(layout,None,policy)
        self.observations=observations

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        depth,layer=divmod(self.count,24)
        self.count+=1
        if module.layer_idx!=layer or mask is not None or dropout:
            raise ValueError("different rectangular attention geometry")
        n=self.layout.prefix
        keep=self.layout.causal
        k,v=k[:,:,:keep.shape[-1]],v[:,:,:keep.shape[-1]]
        if self.policy=="trace" and layer in (3,7,15,23):
            a=explicit(q.float(),k[:,:,:n].float(),v[:,:,:n].float(),scaling)
            b=explicit(q.float(),k[:,:,n:].float(),v[:,:,n:].float(),scaling,keep[:,n:])
            full=merge(a,b)
            checks={}
            for pad in (False,True):
                computed=pieces(q,k,v,n,scaling,pad)
                checks["padded" if pad else "flash"]=dict(
                    past=discrepancy(computed[0][0],a[0]),local=discrepancy(computed[1][0],b[0]),
                    past_lse_max=float((computed[0][1]-a[1]).abs().max()),
                    local_lse_max=float((computed[1][1]-b[1]).abs().max()),
                    total=discrepancy(merge(*computed),full))
            try:
                sdpa=F.scaled_dot_product_attention(q,k,v,attn_mask=keep,scale=scaling)
                checks["sdpa"]=dict(total=discrepancy(sdpa.float(),full))
            except (RuntimeError,NotImplementedError) as exc:
                checks["sdpa"]=dict(error=str(exc).splitlines()[0][:180])
            self.observations.append(dict(depth=depth,layer=layer,checks=checks))
        if self.policy in ("trace","eager"):
            scores=((q@k.transpose(-1,-2))*scaling).masked_fill_(~keep,-torch.inf)
            out=scores.float().softmax(-1).to(v.dtype)@v
        elif self.policy=="fp32":
            out=explicit(q.float(),k.float(),v.float(),scaling,keep)[0].to(q.dtype)
        elif self.policy=="sdpa":
            out=F.scaled_dot_product_attention(q,k,v,attn_mask=keep,scale=scaling)
        elif self.policy in ("flash","padded"):
            out=merge(*pieces(q,k,v,n,scaling,self.policy=="padded")).to(q.dtype)
        else:
            raise ValueError("unknown precision control")
        return out.transpose(1,2).contiguous(),None


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    error=identity()
    if args.check:
        print("FP64 partition error",error)
        return
    prior=read(args.reference)
    tok=AutoTokenizer.from_pretrained(args.ouro,local_files_only=True)
    spec,contexts=questions(args,tok)
    if (prior[0]["revision"]!=REV or json.loads(args.questions.read_text())!=json.loads(json.dumps(spec))
            or spec["books"][0]["name"]!="test/3754.txt" or not args.output):
        raise ValueError("different controls")
    controls={r["query"]:r["arms"]["full"] for r in prior if r["kind"]=="answer" and r["i"]==r["swap"]==0}
    model,_,source=load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row,allow_nan=False)+"\n")
        book=spec["books"][0]
        emit(kind="setup",revision=REV,torch=str(torch.__version__),device=torch.musa.get_device_name(),
             variant=book["variants"][0],fp64_error=error,queries=[book["questions"][j]["id"] for j in (0,3,7)])
        ids=contexts[0][0].to(args.device)
        bank,_=native_build(model,source,ids,CAPACITY,"native")
        last_prompt(model,source,bank,ids)
        supported=list(POLICIES)
        reason=None
        for pos,idx in enumerate((0,3,7)):
            q=book["questions"][idx]
            def run(policy,observations=None):
                return packed(model,source,bank,observations,q["tail_ids"],policy,args.device,NumericRead)
            if pos==0:
                observations=[]
                run("trace",observations)
                if len(observations)!=16:
                    raise ValueError("missing real activations")
                emit(kind="fixed_inputs",observations=observations)
                for a in list(supported):
                    try:
                        run(a)
                    except (RuntimeError,NotImplementedError) as exc:
                        if a!="sdpa":
                            raise
                        supported.remove(a)
                        emit(kind="unavailable",policy=a,message=str(exc).splitlines()[0][:200])
            outputs,times={},{a:[] for a in supported}
            for cycle in (supported, list(reversed(supported))):
                for a in cycle:
                    outputs[a],wall=run(a)
                    times[a].append(wall)
            base=outputs["eager"]
            ref=controls[q["id"]]
            if int(base.argmax())!=ref["top"] or abs(float(base[q["gold"]])-ref["gold_logp"])>.02:
                raise ValueError("different E089 ordinary output")
            arms={
                a:dict(kl_to_eager=distribution_kl(base,v),kl_to_fp32=distribution_kl(outputs["fp32"],v),
                       top=int(v.argmax()),margin=float(v[q["gold"]]-v[q["foil"]]),seconds=times[a])
                for a,v in outputs.items()
            }
            emit(kind="query",query=q["id"],arms=arms)
            print(q["id"],[(a,round(v["kl_to_fp32"],5),round(min(v["seconds"]),3)) for a,v in arms.items()],flush=True)
            if pos==0 and perf_counter()-start>47:
                reason="first query time"
                break
        emit(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("ouro","texts","panel","questions","reference"):
        p.add_argument(key,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
