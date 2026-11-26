"""Compare merged whole-Core LoRA with first- and second-order gated recurrence corrections."""

import argparse
from contextlib import ExitStack
import json
from math import sqrt
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from causal_control import REV, TRAIN_HASH, take
from control_site import task_loss
from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step
from return_head import coda


ARMS = ("lora","secant","static","curve")
RANK = 8


class LowRank(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source
        opts = dict(dtype=torch.float32,device=source.weight.device)
        self.down = nn.Parameter(torch.empty(RANK,source.in_features,**opts))
        self.up = nn.Parameter(torch.zeros(source.out_features,RANK,**opts))
        nn.init.kaiming_uniform_(self.down,a=sqrt(5))
        self.register_buffer("merged",None,persistent=False)

    def forward(self,x):
        if self.merged is not None:
            return F.linear(x,self.merged,self.source.bias)
        y = self.source(x)
        delta = F.linear(F.linear(x.float(),self.down),self.up)
        return (y.float()+2*delta).to(y.dtype)

    @torch.no_grad()
    def merge(self):
        w = self.source.weight
        self.merged = torch.empty_like(w)
        for start in range(0,len(w),1024):
            region = slice(start,start+1024)
            self.merged[region].copy_(w[region].float()+2*(self.up[region]@self.down))


class Gate(nn.Module):
    def __init__(self,source,width,device):
        super().__init__()
        self.source = source
        self.coeffs = nn.Parameter(torch.zeros(3,width,device=device))
        self.arm = "lora"
        self.previous = None

    def forward(self,x):
        if self.arm == "lora":
            return self.source(x)
        g,u = self.source.fc(x).chunk(2,dim=-1)
        active = self.source.nonlin(g)*u
        beta,gamma,eta = self.coeffs.tanh().unbind(0)
        delta = beta*active.float()
        if self.previous is not None:
            pg,pu,last = self.previous
            difference = active.float()-last.float()
            delta = delta+gamma*difference
            if self.arm == "curve":
                eg,eu = 2*g.float()-pg.float(),2*u.float()-pu.float()
                curvature = F.silu(eg)*eu-2*F.silu(g.float())*u.float()+F.silu(pg.float())*pu.float()
                delta = delta+eta*curvature
            elif self.arm == "static":
                delta = delta+eta*(active.float()*g.float().tanh())
        self.previous = (g,u,active)
        return self.source.proj((active.float()+delta).to(active.dtype))


class Bank:
    def __init__(self,model,stack):
        self.linears,self.gates = {},[]

        def replace(owner,key,new):
            old = getattr(owner,key)
            stack.callback(setattr,owner,key,old)
            setattr(owner,key,new)

        def wrap(owner,attr,name):
            adapter = LowRank(getattr(owner,attr))
            self.linears[name] = adapter
            replace(owner,attr,adapter)

        wrap(model.transformer,"adapter","injection")
        for idx,block in enumerate(model.transformer.core_block):
            for attr in ("Wqkv","proj"):
                wrap(block.attn,attr,f"{idx}.attention.{attr}")
            width = block.mlp.proj.in_features
            for attr in ("fc","proj"):
                wrap(block.mlp,attr,f"{idx}.ffn.{attr}")
            gate = Gate(block.mlp,width,model.lm_head.weight.device)
            self.gates.append(gate)
            replace(block,"mlp",gate)

    def reset(self):
        for g in self.gates:
            g.previous = None

    def optimizer(self,arm):
        lora = [p for m in self.linears.values() for p in (m.up,m.down)]
        groups = [dict(params=lora,lr=.0003)]
        if arm != "lora":
            groups.append(dict(params=[g.coeffs for g in self.gates],lr=.004))
        return torch.optim.AdamW(groups,weight_decay=.01,foreach=False)

    def snapshot(self,arm):
        return dict(arm=arm,revision=REV,rank=RANK,
                    linear={k:(m.down.detach().cpu().clone(),m.up.detach().cpu().clone())
                            for k,m in self.linears.items()},
                    gates=[g.coeffs.detach().cpu().clone() for g in self.gates])

    @torch.no_grad()
    def restore(self,snapshot,arm):
        if snapshot["revision"] != REV or snapshot["rank"] != RANK:
            raise ValueError("incompatible adaptation weights")
        for key,m in self.linears.items():
            m.merged = None
            a,b = snapshot["linear"][key]
            m.down.copy_(a)
            m.up.copy_(b)
        for g,coeffs in zip(self.gates,snapshot["gates"],strict=True):
            g.coeffs.copy_(coeffs)
            g.arm = arm
        self.reset()

    def merge(self):
        for m in self.linears.values():
            m.merge()


def rollout(model,bank,e,h,freq):
    bank.reset()
    for t in range(1,5):
        h = step(model,h,e,freq,t)
    bank.reset()
    return h


def train_epoch(model,bank,rows,freq,opt,epoch):
    indices = list(range(len(rows)))
    random.Random(500+epoch).shuffle(indices)
    total = torch.zeros((),device=freq.device)
    params = [p for g in opt.param_groups for p in g["params"]]
    for j in range(0,len(indices),4):
        batch = indices[j:j+4]
        e,h,h8 = [take(rows,batch,k,freq.device) for k in ("e","h0","h8")]
        with torch.no_grad():
            ref = coda(model,h8,freq).log_softmax(-1)
        q = coda(model,rollout(model,bank,e,h,freq),freq).log_softmax(-1)
        loss = task_loss(q,ref,ref.exp())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        total += loss.detach()*len(batch)
    return float(total)/len(rows)


@torch.no_grad()
def score(model,bank,rows,freq,write,arm,kind="article",epoch=3):
    for i,row in rows.items():
        e,h0,h8 = [row[k][None].to(freq.device) for k in ("e","h0","h8")]
        ref = coda(model,h8,freq).log_softmax(-1)
        q = coda(model,rollout(model,bank,e,h0,freq),freq).log_softmax(-1)
        write(kind=kind,i=i,epoch=epoch,arm=arm,**metrics(q,ref,row["ids"][1:].to(freq.device)))


@torch.no_grad()
def native_scores(model,rows,freq,write):
    for i,row in rows.items():
        e,h,h8 = [row[k][None].to(freq.device) for k in ("e","h4","h8")]
        ref = coda(model,h8,freq).log_softmax(-1)
        labels = row["ids"][1:].to(freq.device)
        for d in (4,5,6):
            if d > 4:
                h = step(model,h,e,freq,d)
            pred = coda(model,h,freq).log_softmax(-1)
            write(kind="article",arm=f"native{d}",i=i,**metrics(pred,ref,labels))
        write(kind="article",arm="teacher8",i=i,**metrics(ref,ref,labels))


@torch.no_grad()
def add_initial(model,row,seed,device):
    row["h0"] = initial(model,row["e"][None].to(device),seed)[0].cpu()


def main(args):
    torch.set_num_threads(8)
    started = perf_counter()
    args.outdir.mkdir(exist_ok=True,parents=True)
    model,_ = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    pack = torch.load(args.cache,map_location="cpu",weights_only=True)
    if (panel[-1]["kind"] != "complete" or pack["rev"] != REV or
        pack["manifest"] != json.loads(args.manifest.read_text())):
        raise ValueError("model or panel mismatch")
    rows = pack["rows"]
    for i,row in enumerate(rows):
        add_initial(model,row,206200+i,args.device)
    dev = {}
    for entry in panel:
        if entry.get("partition") == "evaluation":
            i = entry["i"]
            dev[i] = read_row(args.scratch,i)
            add_initial(model,dev[i],panel[0]["seed"]+i,args.device)
    freq = model.freqs_cis[:,:panel[0]["length"]]
    with (args.outdir/"internal.jsonl").open("x",buffering=1) as out, ExitStack() as stack:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,train_sha256=TRAIN_HASH,rank=RANK,alpha=16,batch=4,
              epochs=3,train_tokens=24576,seed=62401,arms=ARMS,torch=str(torch.__version__))
        native_scores(model,dev,freq,write)
        torch.manual_seed(62401)
        bank = Bank(model,stack)
        with torch.no_grad():
            sample = next(iter(dev.values()))
            zero = bank.snapshot("lora")
            for arm in ARMS:
                bank.restore(zero,arm)
                h = rollout(model,bank,sample["e"][None].to(freq.device),sample["h0"][None].to(freq.device),freq)
                if not torch.equal(h[0].cpu(),sample["h4"]):
                    raise ValueError(f"zero initialization changes native path for {arm}")
            bank.restore(zero,"lora")
            write(kind="check",zero_native_equal=True,matrices=len(bank.linears),
                  lora_parameters=sum(m.up.numel()+m.down.numel() for m in bank.linears.values()),
                  gate_parameters=sum(g.coeffs.numel() for g in bank.gates))
        common_opt = bank.optimizer("lora")
        loss = train_epoch(model,bank,rows,freq,common_opt,1)
        del common_opt
        write(kind="fit",epoch=1,arm="shared",kl=loss,seconds=perf_counter()-started)
        shared = bank.snapshot("lora")
        score(model,bank,dev,freq,write,"shared","learning_curve",1)
        print("completed shared epoch",flush=True)
        for arm in ARMS:
            bank.restore(shared,arm)
            opt = bank.optimizer(arm)
            for epoch in (2,3):
                loss = train_epoch(model,bank,rows,freq,opt,epoch)
                write(kind="fit",arm=arm,epoch=epoch,kl=loss,seconds=perf_counter()-started)
                if epoch == 2:
                    score(model,bank,dev,freq,write,arm,"learning_curve",epoch)
            del opt
            if arm == "lora":
                score(model,bank,dev,freq,write,"lora_unmerged")
            torch.save(bank.snapshot(arm),args.outdir/(arm+".pt"))
            bank.merge()
            score(model,bank,dev,freq,write,arm)
            print("merged and scored",arm,flush=True)
        write(kind="complete",seconds=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","cache","manifest","outdir"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
