"""Read earlier depth-addressed past K/V inside the first paid late sweep."""

import argparse
from itertools import combinations_with_replacement
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers

from causal_control import REV
from delayed_secants import attention_history,diagonal_read
from depth_bank_readouts import scores
from huginn_runtime import load_model,step,sync
from logit_direction import digest,read
from middle_entry import expand,initialize
from midpoint_response import token_digest
from return_head import coda


PATHS = ["".join(map(str,seq)) for seq in combinations_with_replacement(range(1,5),4)]
MIX = ("equal","joint","direct_check","pad")


def merged_history(banks,layer_counter,checks):
    native=F.scaled_dot_product_attention
    def apply(q,k,v,*args,**kwargs):
        block=layer_counter[0]
        layer_counter[0]+=1
        width,heads,length,head_dim=q.shape
        if width!=len(MIX):
            raise ValueError("one lane per attention rule is required")
        ix=torch.arange(length,device=q.device)
        future=ix[None,:]>ix[:,None]
        own=(q.float()*k.float()).sum(-1)/sqrt(head_dim)
        values,logs=[],[]
        for d in range(1,5):
            hk,hv=banks[d][block]
            hk=hk.expand(width,-1,-1,-1).contiguous()
            hv=hv.expand(width,-1,-1,-1).contiguous()
            values.append(diagonal_read(q,k,v,(hk,hv),native=native).float())
            s=q.float()@hk.float().transpose(-2,-1)/sqrt(head_dim)
            s[...,ix,ix]=own
            logs.append(s.masked_fill(future,-torch.inf).logsumexp(-1))
        values=torch.stack(values)
        masses=torch.stack(logs).softmax(0).unsqueeze(-1)
        equal=values[:,0].mean(0)
        joint=(masses[:,1]*values[:,1]).sum(0)
        result=torch.stack((equal,joint,values[3,2],values[3,3])).to(q.dtype)
        if checks is not None:
            for lane in (0,1):
                for t in (0,min(41,length-1)):
                    head=3
                    chunks=[]
                    for d in range(1,5):
                        hk,hv=banks[d][block]
                        keys=torch.cat((hk[0,head,:t],k[lane,head,t:t+1])).cpu().double()
                        val=torch.cat((hv[0,head,:t],v[lane,head,t:t+1])).cpu().double()
                        log=keys@q[lane,head,t].cpu().double()/sqrt(head_dim)
                        chunks.append((log,val))
                    if lane==0:
                        ref=torch.stack([a.softmax(0)@b for a,b in chunks]).mean(0)
                    else:
                        a,b=(torch.cat(c) for c in zip(*chunks))
                        ref=a.softmax(0)@b
                    ratio=float((result[lane,head,t].cpu().double()-ref).norm()/ref.norm().clamp_min(1e-12))
                    if not ratio<.02:
                        raise ValueError(f"merged read differs from explicit double prefix: {ratio}")
                    checks.append(dict(layer=block,rule=MIX[lane],t=t,error=ratio))
        return result
    return apply


@torch.inference_mode()
def run(args):
    start=perf_counter()
    archive,ref=read(args.archive),read(args.reference)
    docs=[r for r in archive if r["kind"]=="document"]
    if (ref[0]["reference_sha256"]!=digest(args.archive) or ref[-1].get("positions")!=2048
            or archive[0]["revision"]!=REV or archive[0]["test_sha256"]!=digest(args.assets/"test.parquet")
            or archive[0]["pg19_sha256"]!=digest(args.books) or len(docs)!=16):
        raise ValueError("model, corpus or earlier comparison differs")
    baseline={(r["corpus"],r["i"]):r for r in ref if r.get("arm")=="raw4"}
    model,_=load_model(args.assets/"huginn",args.device)
    if model.config.test_time_noise or len(model.transformer.core_block)!=4:
        raise ValueError("requires deterministic four-block core")
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=archive[0]["wiki_revision"],test_sha256=archive[0]["test_sha256"],
             pg19_sha256=archive[0]["pg19_sha256"],archive_sha256=digest(args.archive),reference_sha256=digest(args.reference),
             protocol_sha256=digest(args.protocol),rules=PATHS,torch=str(torch.__version__),
             transformers=transformers.__version__,device=torch.musa.get_device_name())
        for doc in docs:
            key=doc["corpus"],doc["i"]
            cpu=torch.tensor(doc["inputs"])
            if token_digest(cpu)!=doc["token_sha256"]:
                raise ValueError("changed reference window")
            e,h0,freq=initialize(model,cpu,doc["seed"],args.device)
            state=h0
            banks={}
            for d in range(1,9):
                with attention_history() as kv:
                    state=step(model,state,e,freq,d)
                banks[d]=kv
                if d==7:
                    with attention_history() as final:
                        coda(model,state,freq)
            teacher=coda(model,state,freq)[0].log_softmax(-1)
            labels=cpu[1:].to(args.device)
            checks=[] if doc["i"]==0 else None
            groups=[PATHS[i:i+4] for i in range(0,len(PATHS),4)]
            for group in [*groups,list(MIX)]:
                is_mix=group[0]=="equal"
                length=len(group)
                group=group+["4444"]*(4-length)
                h=h0.expand(4,-1,-1).contiguous()
                em=e.expand_as(h).contiguous()
                if is_mix:
                    counter=[0]
                    with patch.object(F,"scaled_dot_product_attention",merged_history(banks,counter,checks)):
                        h=step(model,h,em,freq,4)
                    if counter[0]!=4:
                        raise ValueError("some physical layers never saw the mixed history")
                else:
                    addressed=[]
                    for layer in range(4):
                        rows=[banks[int(path[layer])][layer] for path in group]
                        addressed.append(tuple(torch.cat(part,dim=0) for part in zip(*rows,strict=True)))
                    with attention_history(addressed):
                        h=step(model,h,em,freq,4)
                for d in range(5,8):
                    with attention_history(expand(banks[d],4)):
                        h=step(model,h,em,freq,d)
                with attention_history(expand(final,4)):
                    logits=coda(model,h,freq)
                for name,l in zip(group[:length],logits,strict=False):
                    if name=="pad":
                        continue
                    observed=scores(l,teacher,labels)
                    if name in ("4444","direct_check") and any(observed[f]!=baseline[key][f] for f in observed):
                        raise ValueError(f"{name} failed the archived per-position direct-entry check")
                    emit(kind="arm",corpus=key[0],i=key[1],arm=name,**observed)
            emit(kind="document",corpus=key[0],i=key[1],seed=doc["seed"],token_sha256=doc["token_sha256"],
                 last_layer_pairs=banks[4][-1][0].shape[1:4],checks=checks or [])
        sync(args.device)
        if out.tell()>4*2**20:
            raise ValueError("evidence too large")
        emit(kind="complete",positions=2048,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","archive","reference","protocol","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
