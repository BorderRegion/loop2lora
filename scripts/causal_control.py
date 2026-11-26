"""Distill four frozen nonlinear calls using either a persistent, refreshed, or ordinary low-rank control."""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from control_site import adjusted, task_loss
from evaluate import metrics, read_row
from huginn_runtime import article_panel, initial, load_model, step
from return_head import coda


TRAIN_HASH = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
REV = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
ARMS = ("constant","persistent","refreshed","lora")


class Controller(nn.Module):
    def __init__(self, arm, basis, scale_e, scale_h):
        super().__init__()
        self.arm = arm
        d, r = basis.shape
        self.basis = nn.Parameter(basis.clone()*sqrt(d/r))
        self.register_buffer("scale_e",scale_e)
        self.register_buffer("scale_h",scale_h)
        if arm == "constant":
            self.fixed = nn.Parameter(torch.zeros(r))
        elif arm == "lora":
            self.down = nn.Linear(2*d,r,bias=False)
            nn.init.zeros_(self.down.weight)
        else:
            self.down = nn.Linear(2*d,96)
            self.mix = nn.Linear(96,r)
            nn.init.zeros_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)

    def forward(self, e, h):
        if self.arm == "constant":
            z = .5*self.fixed.tanh()
        else:
            x = torch.cat((e.float()/self.scale_e, h.float()/self.scale_h),dim=-1)
            if self.arm == "lora":
                z = .1*self.down(x)
            else:
                z = .5*self.mix(F.silu(self.down(x))).tanh()
        return z @ self.basis.T

    def optimizer(self):
        groups = [{"params":[self.basis],"lr":.0008}]
        if self.arm == "constant":
            groups.append({"params":[self.fixed],"lr":.015})
        else:
            groups.append({"params":self.down.parameters(),"lr":.00045})
            if self.arm != "lora":
                groups.append({"params":self.mix.parameters(),"lr":.003})
        return torch.optim.AdamW(groups,weight_decay=.01,foreach=False)


def rollout(model, controller, e, h1, freq):
    h = h1
    control = None
    for t in (2,3,4):
        if t == 2 or controller.arm in ("refreshed","lora"):
            control = controller(e,h)
        h = step(model,adjusted(h,control),e,freq,t)
    return h


@torch.no_grad()
def validation_rows(model, src, panel, freq):
    rows = {}
    for item in panel:
        if item.get("partition") != "evaluation":
            continue
        i = item["i"]
        row = read_row(src,i)
        e = row["e"][None].to(freq.device)
        h1 = step(model,initial(model,e,panel[0]["seed"]+i),e,freq,1)
        rows[i] = dict(e=row["e"],h1=h1[0].cpu(),h4=row["h4"],h8=row["h8"],ids=row["ids"])
    return rows


@torch.no_grad()
def training_rows(model,tok,args,pos,freq):
    if hashlib.sha256(args.train.read_bytes()).hexdigest() != TRAIN_HASH:
        raise ValueError("training file fingerprint mismatch")
    documents = article_panel(args.train,tok,len(pos),256,62020)
    manifest = [meta for meta,_ in documents]
    if args.cache.exists():
        pack = torch.load(args.cache,map_location="cpu",weights_only=True)
        if pack["manifest"] != manifest or pack["rev"] != REV:
            raise ValueError("training trajectory fingerprint mismatch")
        return pack["rows"],manifest
    rows = []
    for start in range(0,len(documents),4):
        group = documents[start:start+4]
        ids = torch.stack([x for _,x in group])
        e, _ = model.embed_inputs(ids[:,:-1].to(pos.device),position_ids=pos)
        h = torch.cat([initial(model,e[j:j+1],206200+i) for j,i in enumerate(range(start,start+len(group)))])
        stored = {"e":e.cpu(),"ids":ids}
        for t in range(1,9):
            h = step(model,h,e,freq,t)
            if t in (1,4,8):
                stored[f"h{t}"] = h.cpu()
        rows.extend({k:v[j].clone() for k,v in stored.items()} for j in range(len(group)))
    temp = args.cache.with_suffix(".partial")
    torch.save(dict(rows=rows,manifest=manifest,rev=REV),temp)
    temp.replace(args.cache)
    return rows,manifest


def take(rows, indices, key, device):
    return torch.stack([rows[i][key] for i in indices]).to(device)


def rms(rows,key):
    val = sum(r[key].float().square().mean(0) for r in rows)/len(rows)
    return val.clamp_min(.0025).sqrt()


@torch.no_grad()
def evaluate(model, dev, freq, write, ctrl=None, epoch=None):
    for i,row in dev.items():
        e,h1,h4,h8 = [row[k][None].to(freq.device) for k in ("e","h1","h4","h8")]
        labels = row["ids"][1:].to(freq.device)
        ref = coda(model,h8,freq).log_softmax(-1)
        if ctrl is None:
            h5 = step(model,h4,e,freq,5)
            states = {"native4":h4,"native5":h5,"native6":step(model,h5,e,freq,6),"teacher8":h8}
        else:
            states = {ctrl.arm: rollout(model,ctrl,e,h1,freq)}
        for arm,state in states.items():
            pred = coda(model,state,freq).log_softmax(-1)
            write(kind="article" if epoch in (3,None) else "learning_curve",i=i,arm=arm,epoch=epoch,
                  **metrics(pred,ref,labels))


def main(args):
    torch.set_num_threads(8)
    model,tok = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("incomplete reference")
    pos = torch.arange(panel[0]["length"],device=args.device)
    freq = model.freqs_cis.index_select(1,pos)
    basis = torch.load(args.bases,map_location="cpu",weights_only=True)["persistent"]
    start = perf_counter()
    args.outdir.mkdir(exist_ok=True,parents=True)
    with (args.outdir/"control.jsonl").open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",model_revision=REV,train_sha256=TRAIN_HASH,arms=ARMS,epochs=3,
              params_group_lr=[.0008,.00045,.003],constant_lr=.015,seed=62020,batch=4,tokens=24576)
        rows,manifest = training_rows(model,tok,args,pos,freq)
        (args.outdir/"train_panel.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print("captured training trajectories",flush=True)
        dev = validation_rows(model,args.scratch,panel,freq)
        scale_e,scale_h = rms(rows,"e"),rms(rows,"h1")
        evaluate(model,dev,freq,write)
        for arm in ARMS:
            torch.manual_seed(619)
            ctrl = Controller(arm,basis,scale_e,scale_h).to(freq.device)
            opt = ctrl.optimizer()
            with torch.no_grad():
                sample = next(iter(dev.values()))
                h = rollout(model,ctrl,sample["e"][None].to(freq.device),sample["h1"][None].to(freq.device),freq)
                if not torch.equal(h[0].cpu(),sample["h4"]):
                    raise RuntimeError("zero-initialized controller alters native state")
            for epoch in range(1,4):
                order = list(range(len(rows)))
                random.Random(500+epoch).shuffle(order)
                losses = []
                for j in range(0,len(rows),4):
                    batch = order[j:j+4]
                    e,h1,h8 = [take(rows,batch,k,freq.device) for k in ("e","h1","h8")]
                    with torch.no_grad():
                        ref = coda(model,h8,freq).log_softmax(-1)
                    pred = coda(model,rollout(model,ctrl,e,h1,freq),freq).log_softmax(-1)
                    loss = task_loss(pred,ref,ref.exp())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(ctrl.parameters(),1.)
                    opt.step()
                    losses.append(loss.detach().item())
                write(kind="train",arm=arm,epoch=epoch,kl=sum(losses)/len(losses),seconds=perf_counter()-start)
                evaluate(model,dev,freq,write,ctrl,epoch)
                print(arm,epoch,flush=True)
            torch.save(ctrl.cpu().state_dict(),args.outdir/(arm+".pt"))
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","train","cache","bases","outdir"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
