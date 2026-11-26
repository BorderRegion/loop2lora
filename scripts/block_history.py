"""Test whether a measured deep representative can transport nearby first-pass KV."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from core_depth_report import read
from history_rows import install
from layer_history import REV,digest
from natural_decode import run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt,reader_for
from recurrent_prefill import quality
from request_budget import prefill
from unrefined_history import GroupReader,last_with


PLAIN=("recent_equal","sample_only","weighted")
FIT=("scalar","linear")


class DropRows(GroupReader):
    def __init__(self,base,bank,arm,dense=False):
        super().__init__(base,bank,"drop",dense)
        self.policy=arm

    def outside_positions(self,ids):
        if self.policy=="sample_only":
            return super().outside_positions(ids)&(ids%8!=7)
        extra=(self.cut-16)//8
        return (ids>=16)&(ids<self.cut-extra)


def ridge(x,y):
    xt=x.transpose(1,2)
    gram=(xt@x).cpu()
    corr=(xt@y).cpu()
    diag=gram.diagonal(dim1=-2,dim2=-1)
    diag.add_(.01*diag.mean(-1,keepdim=True).clamp_min(1e-8))
    return torch.linalg.solve(gram,corr).to(x.device,torch.bfloat16)


def fit(x,y):
    mx,my=x.mean(1,keepdim=True),y.mean(1,keepdim=True)
    absolute=ridge(x-mx,y-my)
    gx=x.unflatten(1,(-1,8))
    gy=y.unflatten(1,(-1,8))
    dx=(gx-gx[:,:,-1:]).flatten(1,2)
    dy=(gy-gy[:,:,-1:]).flatten(1,2)
    scalar=(dx*dy).sum((1,2))/(1.01*dx.square().sum((1,2))).clamp_min(1e-8)
    return dict(mx=mx,my=my,absolute=absolute,scalar=scalar[:,None,None],linear=ridge(dx,dy))


class BlockHistory:
    def __init__(self,bank,model,source):
        self.bank=bank
        self.cut=bank.prefix-(bank.prefix//4-16)
        self.rotate_half=source.rotate_half
        device=bank.buffers[0][0].device
        pos=torch.arange(bank.prefix,device=device)
        cos,sin=model.model.rotary_emb(bank.buffers[0][0],pos[None])
        self.cos,self.sin=cos[0].float(),sin[0].float()
        self.norm=self.cos.square()+self.sin.square()
        if self.cos.shape[-1]!=128 or float(self.norm.min())<.5:
            raise ValueError("unexpected rotary geometry")
        self.region=slice(16,self.cut)
        self.anchor=slice(23,self.cut,8)
        starts=torch.arange(self.cut,bank.prefix-8,32,device=device)
        calibration=(starts[:,None]+pos[:8]).flatten()
        self.calibrated_rows=len(calibration)
        self.data={}
        for layer in range(24):
            for c in (0,1):
                shallow=bank.buffers[layer][c][0]
                x=self.unrotate(shallow[:,calibration],calibration,c)
                for d in (1,2):
                    deep=bank.buffers[24*d+layer][c][0]
                    y=self.unrotate(deep[:,calibration],calibration,c)
                    terms=fit(x,y)
                    anchors=deep[:,self.anchor].clone()
                    terms["anchor_native"]=anchors
                    terms["anchor"]=self.unrotate(anchors,self.anchor,c)
                    terms["mean_native"]=deep[:,self.region].unflatten(1,(-1,8)).mean(2,dtype=torch.float32).to(deep.dtype)
                    self.data[d,layer,c]=terms

    def unrotate(self,vector,indices,component):
        x=vector.float()
        if component:
            return x
        return (x*self.cos[indices]-self.rotate_half(x)*self.sin[indices])/self.norm[indices]

    def rerotate(self,x,c):
        if c:
            return x.bfloat16()
        return (x*self.cos[self.region]+self.rotate_half(x)*self.sin[self.region]).bfloat16()

    def build(self,arm,d,layer,c):
        fields=self.data[d,layer,c]
        if arm in ("weighted","true_mean"):
            rep=fields["anchor_native" if arm=="weighted" else "mean_native"]
            return rep[:,:,None].expand(-1,-1,8,-1).flatten(1,2)
        source=self.bank.buffers[layer][c][0,:,self.region]
        x=self.unrotate(source,self.region,c)
        if arm=="absolute":
            pred=((x-fields["mx"]).bfloat16()@fields["absolute"]).float()+fields["my"]
        else:
            g=x.unflatten(1,(-1,8))
            delta=(g-g[:,:,-1:]).flatten(1,2)
            increment=delta*fields["scalar"] if arm=="scalar" else (delta.bfloat16()@fields["linear"]).float()
            pred=(fields["anchor"][:,:,None]+increment.unflatten(1,(-1,8))).flatten(1,2)
        result=self.rerotate(pred,c)
        result[:,7::8]=fields["anchor_native"]
        return result

    def apply(self,arm):
        for layer in range(24):
            for c in (0,1):
                for d in (1,2):
                    dest=self.bank.buffers[d*24+layer][c][0,:,self.region]
                    dest.copy_(self.build(arm,d,layer,c))
                    if d==2:
                        self.bank.buffers[72+layer][c][0,:,self.region].copy_(dest)


def replication(metrics):
    best_plain=min(PLAIN,key=lambda a:metrics[a]["kl"])
    baseline=min(metrics[best_plain]["kl"],metrics["absolute"]["kl"])
    eligible=[a for a in FIT if (metrics[a]["kl"]<=.02 and metrics[a]["nll_excess"]<=.05
                                  and metrics[a]["kl"]<=.8*baseline)
              or (metrics[a]["kl"]<=.04 and metrics[a]["kl"]<=.7*baseline)]
    strict=[a for a in FIT if metrics[a]["kl"]<=.02 and metrics[a]["nll_excess"]<=.05]
    keep=list(dict.fromkeys([min(FIT,key=lambda a:metrics[a]["kl"]),*eligible,*(strict if len(strict)==2 else [])]))
    ordinary=list(PLAIN) if eligible else [best_plain]
    return ["native","three",*ordinary,"true_mean","absolute",*keep]


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    ref=read(args.reference)
    if ref[0]["revision"]!=REV:
        raise ValueError("different model")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    ground={(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    model,tok,source=load_ouro(args.ouro,args.device)
    n=ref[0]["prefix"]
    arms=["native","three",*PLAIN,"true_mean","absolute",*FIT]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=n,deep_positions=n//4+(n-n//4)//8)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            doc=docs[name]
            if (offset,digest(cpu),cpu[n:].tolist())!=(doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different input")
            ids=cpu.to(args.device)
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,labels=doc["labels"],arms=arms)
            bank,_=prefill(model,source,ids[:n],len(ids),"musa_flash",1)
            prepared=None
            metrics={}
            for arm in arms:
                if arm=="three":
                    install(bank,None,"three",None,args.device)
                is_drop=arm in ("sample_only","recent_equal")
                if arm not in ("native","three") and not is_drop:
                    if prepared is None:
                        prepared=BlockHistory(bank,model,source)
                        write(kind="calibration",i=i,words=prepared.calibrated_rows)
                    prepared.apply(arm)
                first=last_with(model,source,bank,ids,arm,DropRows) if is_drop else last_prompt(model,source,bank,ids)
                core=reader_for(bank,model,args.device)
                reader=DropRows(core,bank,arm) if is_drop else core
                suffix,_=run_arm(model,source,bank,ids,n,"shared4096",args.device,reader)
                outputs=torch.cat((first[None],suffix))
                if arm=="native":
                    teacher=outputs
                metric=quality(outputs,teacher,cpu[n:])
                write(kind="arm",i=i,arm=arm,**metric)
                if arm in ("native","three"):
                    previous=ground[i,arm]
                    if abs(previous["kl"]-metric["kl"])>.001 or max(abs(a-b) for a,b in zip(previous["nll"],metric["nll"],strict=True))>.02:
                        raise ValueError("original decoded control differs")
                metrics[arm]=metric
                print(i,arm,round(metric["kl"],5),round(metric["nll_excess"],4),round(perf_counter()-tick,1),flush=True)
            elapsed=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            if i==0:
                arms=replication(metrics)
                write(kind="decision",second=arms,stop=elapsed>150)
                if elapsed>150:
                    break
            del prepared,reader,core,bank
            torch.musa.empty_cache()
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
