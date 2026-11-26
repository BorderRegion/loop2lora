"""Separate outside-group softmax mass from its conditional content in a mixed-depth prompt."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from cache_layout import PaddedFull
from core_depth_report import read
from history_rows import install
from layer_history import REV,digest
from natural_decode import run_arm
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt,reader_for
from recurrent_prefill import quality
from request_budget import prefill


BASE=("native","three","drop","true_mass","true_content","stale")
PREDICTED=("estimated_mass","estimated_joint")


def log_partition(scores,mask):
    return scores.masked_fill(~mask,-torch.inf).logsumexp(-1,keepdim=True)


def conditional(scores,values,mask):
    weights=scores.masked_fill(~mask,-torch.inf).softmax(-1)
    return weights.to(values.dtype)@values


class GroupReader:
    def __init__(self,base,bank,arm,dense=False):
        self.base,self.bank,self.arm,self.dense=base,bank,arm,dense
        n=bank.prefix
        self.cut=n-(n//4-16)
        device=bank.buffers[0][0].device
        self.columns=torch.arange(bank.capacity,device=device)
        self.stats=torch.zeros(3,24,5,device=device) if arm=="stale" and not dense else None

    @property
    def count(self):
        return self.base.count

    def begin(self,pos):
        self.pos=pos
        self.base.begin(pos)

    def outside_positions(self,ids):
        return (ids>=16)&(ids<self.cut)

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        depth,layer=divmod(self.count,24)
        if depth==0:
            return self.base(module,q,k,v,mask,scaling,dropout=dropout,**kwargs)
        if mask is not None or dropout or module.layer_idx!=layer:
            raise ValueError("unexpected causal attention call")
        self.base.count+=1
        ids=self.columns[None] if self.dense else self.base.selected[layer]
        def gather(data):
            return data if self.dense else data[0,self.base.heads,ids][None]
        present=(ids<=self.pos)[None,:,None,:]
        outside=self.outside_positions(ids)[None,:,None,:]&present
        inside=~outside&present
        keys,values=gather(k),gather(v)
        scores=((q@keys.transpose(-1,-2))*scaling).float().masked_fill(~present,-torch.inf)
        if self.arm=="drop":
            output=conditional(scores,values,inside)
        else:
            shallow_k,shallow_v=self.bank.buffers[layer]
            early_k=gather(shallow_k)
            early=((q@early_k.transpose(-1,-2))*scaling).float().masked_fill(~present,-torch.inf)
            if self.arm in PREDICTED:
                # The main physical bank already contains only first-pass KV outside.
                calibration=((ids>=self.cut)&(ids<self.bank.prefix-256))[None,:,None,:]&present
                calibration=torch.where(calibration.any(-1,keepdim=True),calibration,inside)
                delta=log_partition(scores,calibration)-log_partition(early,calibration)
                p=(scores+torch.where(outside,delta,0.)).softmax(-1)
                output=p.to(values.dtype)@values
                if self.arm=="estimated_joint":
                    shift=conditional(scores,values,calibration).float()-conditional(early,gather(shallow_v),calibration).float()
                    output=(output.float()+(p*outside).sum(-1,keepdim=True)*shift).to(values.dtype)
            else:
                deep_z=log_partition(scores,outside)
                early_z=log_partition(early,outside)
                delta=torch.where(outside.any(-1,keepdim=True),deep_z-early_z,0.)
                if self.arm=="true_content":
                    # Exact conditional content and old total outside mass.
                    scores=scores-torch.where(outside,delta,0.)
                else:
                    mixed=torch.where(outside,early,scores)
                    if self.stats is not None:
                        exact_mass=(scores.softmax(-1)*outside).sum(-1)
                        stale_mass=(mixed.softmax(-1)*outside).sum(-1)
                        metrics=(stale_mass,exact_mass,(stale_mass-exact_mass).abs(),
                                 (stale_mass>exact_mass+.1).float(),(exact_mass>stale_mass+.1).float())
                        self.stats[depth-1,layer]+=torch.stack([x.mean() for x in metrics])
                    scores=mixed if self.arm=="stale" else mixed+torch.where(outside,delta,0.)
                    values=torch.where(outside.transpose(-1,-2),gather(shallow_v),values)
                output=scores.softmax(-1).to(values.dtype)@values
        return output.transpose(1,2).contiguous(),None


def last_with(model,source,bank,ids,arm,reader_class=GroupReader):
    reader=reader_class(PaddedFull(),bank,arm,dense=True)
    bank.pos=bank.prefix-1
    reader.begin(bank.pos)
    at=torch.tensor([bank.pos],device=ids.device)
    with patch.object(source,"eager_attention_forward",reader):
        logits=decode(model,bank,ids[bank.pos:bank.pos+1][None],at,4)
    if reader.count!=96:
        raise ValueError("incomplete final prompt word")
    return logits.float().log_softmax(-1).cpu()


def flatten_outside(bank):
    cut=bank.prefix-(bank.prefix//4-16)
    for l in range(24):
        for d in (1,2,3):
            for dst,src in zip(bank.buffers[d*24+l],bank.buffers[l],strict=True):
                dst[:,:,16:cut].copy_(src[:,:,16:cut])


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    ref=read(args.reference)
    if ref[0]["revision"]!=REV:
        raise ValueError("different model revision")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    original={(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    old=next(r for r in read(args.checked) if r["kind"]=="arm" and r["arm"]=="recent_4")
    n=ref[0]["prefix"]
    model,tok,source=load_ouro(args.ouro,args.device)
    arms=[*BASE,*PREDICTED]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=n)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            doc=docs[name]
            if (offset,digest(cpu),cpu[n:].tolist())!=(doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different book or labels")
            ids=cpu.to(args.device)
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,labels=doc["labels"],arms=arms)
            bank,_=prefill(model,source,ids[:n],len(ids),"musa_flash",1)
            metrics={}
            mixed=False
            for arm in arms:
                if arm=="three":
                    install(bank,None,"three",None,args.device)
                if arm in PREDICTED and not mixed:
                    flatten_outside(bank)
                    mixed=True
                if mixed and arm not in PREDICTED:
                    raise ValueError("diagnostic asked for discarded KV")
                ordinary=arm in ("native","three")
                first=last_prompt(model,source,bank,ids) if ordinary else last_with(model,source,bank,ids,arm)
                core=reader_for(bank,model,args.device)
                reader=core if ordinary else GroupReader(core,bank,arm)
                suffix,_=run_arm(model,source,bank,ids,n,"shared4096",args.device,reader)
                predictions=torch.cat((first[None],suffix))
                if arm=="native":
                    teacher=predictions
                metric=quality(predictions,teacher,cpu[n:])
                metrics[arm]=metric
                write(kind="arm",i=i,arm=arm,**metric)
                control=original[i,arm] if ordinary else old if i==0 and arm=="stale" else None
                if control is not None:
                    if (abs(metric["kl"]-control["kl"])>.001 or
                        max(abs(a-b) for a,b in zip(metric["nll"],control["nll"],strict=True))>.02):
                        raise ValueError("unmatched native or mixed control")
                if arm=="stale":
                    write(kind="mass",i=i,columns=["stale","deep","absolute_difference","over_by_0.1","under_by_0.1"],
                          by_depth_layer=(reader.stats/len(suffix)).tolist())
                print(i,arm,round(metric["kl"],5),round(metric["nll_excess"],4),round(perf_counter()-tick,1),flush=True)
            elapsed=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            if i==0:
                viable=[a for a in PREDICTED if metrics[a]["kl"]<=.02 and metrics[a]["nll_excess"]<=.05]
                choices=list(PREDICTED) if len(viable)==2 else [min(PREDICTED,key=lambda a:metrics[a]["kl"])]
                arms=[*BASE,*choices]
                write(kind="decision",second=arms,stop=elapsed>160)
                if elapsed>160:
                    break
            del reader,core,bank
            torch.musa.empty_cache()
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","checked","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
