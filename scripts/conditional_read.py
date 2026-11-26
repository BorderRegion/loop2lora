"""Fit causal second reads over the same frozen value bank and verify their single-scan form."""

import argparse
import json
from math import sqrt
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from causal_control import REV,TRAIN_HASH
from evaluate import read_row
from huginn_runtime import initial,load_model,step


GROUPS = 8
ARMS = ("static","query","feedback","second_query")


def unit(x):
    return x*x.square().mean(-1,keepdim=True).clamp_min(1e-8).rsqrt()


def energy(error,weight):
    projected = F.linear(error.transpose(1,2).flatten(2),weight)
    return projected.square().sum(-1)


class Capture:
    def __init__(self,positions):
        self.positions = positions
        self.native = F.scaled_dot_product_attention
        self.data = [{} for _ in range(4)]

    def observe(self,q,k,v,*args,**kwargs):
        out = self.native(q,k,v,*args,**kwargs)
        sel = self.positions
        rec = self.data[self.layer]
        if self.depth == 4:
            query,key,val = q[0,:,sel],k[0],v[0]
            forbidden = torch.arange(k.shape[2],device=q.device)[None,:] > sel[:,None]
            scores = query.float()@key.float().transpose(1,2)/sqrt(q.shape[-1])
            probs = scores.masked_fill(forbidden[None],-torch.inf).softmax(-1)
            rec.update(q=query.cpu(),k=key.cpu(),v=val.cpu(),current=val[:,sel].cpu(),p=probs.cpu())
        elif self.depth == 8:
            rec["target"] = out[0,:,sel].cpu()
        self.layer += 1
        return out


@torch.no_grad()
def collect(model,e,seed,positions,device,expected):
    e = e.to(device)
    h = initial(model,e,seed)
    freq = model.freqs_cis[:,:e.shape[1]]
    capt = Capture(torch.tensor(positions,device=device))
    with patch.object(F,"scaled_dot_product_attention",capt.observe):
        for t in range(1,9):
            capt.depth,capt.layer = t,0
            h = step(model,h,e,freq,t)
            if capt.layer != len(capt.data):
                raise ValueError("incomplete physical layer capture")
    if expected is not None and not torch.equal(h[0].cpu(),expected):
        raise ValueError("capturing altered the target")
    return capt.data


class Reader(nn.Module):
    def __init__(self,arm,heads,dim):
        super().__init__()
        self.arm = arm
        self.split = nn.Parameter(torch.randn(heads,dim,GROUPS)/sqrt(dim))
        self.from_q = nn.Parameter(torch.zeros(heads,dim,GROUPS))
        self.from_input = nn.Parameter(torch.zeros_like(self.from_q))
        self.bias = nn.Parameter(torch.zeros(heads,1,GROUPS))

    def forward(self,row,diagnose=False):
        p,v,q = row["p"],row["v"].float(),row["q"].float()
        first = p@v
        score = self.bias
        if self.arm != "static":
            source = row["current"].float() if self.arm == "query" else first
            score = score+(unit(q)@self.from_q)+(unit(source)@self.from_input)
        gains = 5*score.tanh()
        if self.arm == "second_query":
            delta = (.6*gains)@self.split.transpose(-1,-2)
            delta = delta*q.square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
            shift = delta@row["k"].float().transpose(-1,-2)/sqrt(q.shape[-1])
            logits = (p.clamp_min(1e-35).log()+shift).masked_fill(p==0,-torch.inf)
            return logits.softmax(-1)@v,None
        partition = (1.5*(unit(v)@self.split)).softmax(-1)
        factors = gains.exp()@partition.transpose(-1,-2)
        reweighted = p*factors
        direct = (reweighted/reweighted.sum(-1,keepdim=True))@v
        if not diagnose:
            return direct,None
        contributions = p.unsqueeze(-1)*partition.unsqueeze(2)
        masses = contributions.sum(-2)
        numerators = contributions.transpose(-1,-2)@v.unsqueeze(2)
        means = numerators/masses.clamp_min(1e-30).unsqueeze(-1)
        group_p = masses*gains.exp()
        weights = group_p/group_p.sum(-1,keepdim=True)
        folded = (weights.unsqueeze(-1)*means).sum(-2)
        diff = (folded-direct).abs().max().item()
        rms = float((folded-direct).norm()/direct.norm().clamp_min(1e-12))
        if rms > 2e-5:
            raise ValueError(f"direct/one-pass second read discrepancy {diff}, {rms}")
        return direct,(means,rms,diff)


@torch.no_grad()
def oracle_error(means,output,target,weight):
    """Floating-point feasible search over the fitted conditional group means."""
    z = output
    b,h,q,r,d = means.shape
    for _ in range(32):
        residual = F.linear((z-target).transpose(1,2).flatten(2),weight)
        grad = (residual@weight).reshape(b,q,h,d).transpose(1,2)
        choice = (means*grad.unsqueeze(-2)).sum(-1).argmin(-1,keepdim=True)
        atom = means.gather(3,choice.unsqueeze(-1).expand(-1,-1,-1,1,d)).squeeze(3)
        step_out = F.linear((atom-z).transpose(1,2).flatten(2),weight)
        frac = (-(step_out*residual).sum(-1)/step_out.square().sum(-1).clamp_min(1e-24)).clamp(0,1)
        z = z+frac[:,None,:,None]*(atom-z)
    return energy(z-target,weight).sum().item()


def fit(reader,rows,weight,layer,write):
    opt = torch.optim.AdamW(reader.parameters(),lr=.008,weight_decay=.002,foreach=False)
    for epoch in range(4):
        generator = torch.Generator().manual_seed(62710+epoch)
        order = torch.randperm(len(rows["p"]),generator=generator).to(weight.device)
        total_err = weight.new_zeros(())
        total_base = weight.new_zeros(())
        for ix in order.split(8):
            batch = {k:v[ix] for k,v in rows.items()}
            target = batch["target"].float()
            base = batch["p"]@batch["v"].float()
            raw = energy(base-target,weight).sum()
            pred,_ = reader(batch)
            err = energy(pred-target,weight).sum()
            opt.zero_grad(set_to_none=True)
            (err/raw.clamp_min(1e-10)).backward()
            nn.utils.clip_grad_norm_(reader.parameters(),2.)
            opt.step()
            total_err += err.detach()
            total_base += raw
        write(kind="fit",layer=layer,arm=reader.arm,epoch=epoch+1,
              training_explained=float(1-total_err/total_base))


@torch.no_grad()
def evaluate(reader,development,layer,weight,expected,write):
    for corpus,i,layers in development:
        row = {k:v[None].to(weight.device) for k,v in layers[layer].items()}
        target = row["target"].float()
        base = row["p"]@row["v"].float()
        raw = energy(base-target,weight).sum().item()
        if abs(raw/expected[corpus,i,layer]-1) > .0002:
            raise ValueError("raw projection error differs from the E026 audit")
        pred,diagnostic = reader(row,diagnose=reader.arm=="feedback")
        data = dict(kind="readout",corpus=corpus,i=i,layer=layer,arm=reader.arm,baseline=raw,
                    squared_error=energy(pred-target,weight).sum().item())
        if diagnostic is not None:
            means,rms,peak = diagnostic
            data.update(fold_relative_rms=rms,fold_max_absolute=peak,
                        group_oracle_error=oracle_error(means,pred,target,weight))
        write(**data)


def main(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    args.outdir.mkdir(exist_ok=True,parents=True)
    model,_ = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    audit = [json.loads(s) for s in args.audit.read_text().splitlines()]
    pack = torch.load(args.cache,map_location="cpu",weights_only=True)
    if (audit[-1]["kind"] != "complete" or pack["rev"] != REV
        or pack["manifest"] != json.loads(args.manifest.read_text())):
        raise ValueError("training panel or feasibility audit mismatch")
    expected = {(r["corpus"],r["i"],r["layer"]):sum(r["baseline"]) for r in audit
                if r["kind"]=="hull" and r["future"]==8 and r["bank"]=="four"}
    books = json.loads(args.books.read_text())["records"]
    with (args.outdir/"reads.jsonl").open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,train_sha256=TRAIN_HASH,groups=GROUPS,arms=ARMS,epochs=4,
              train_documents=len(pack["rows"]),queries_per_document=16,torch=str(torch.__version__))
        train = []
        for i,row in enumerate(pack["rows"]):
            rng = random.Random(62700+i)
            positions = [rng.randrange(j*6,(j+1)*6) for j in range(16)]
            train.append(collect(model,row["e"][None],206200+i,positions,args.device,row["h8"] if i==0 else None))
        del pack
        dev = []
        for rec in [v for v in audit if v["kind"]=="document"]:
            corpus,i = rec["corpus"],rec["i"]
            if corpus == "wiki":
                wiki = read_row(args.scratch,i)
                e,reference = wiki["e"][None],wiki["h8"]
            else:
                book = books[i]
                if book["sha256"] != rec["sha256"]:
                    raise ValueError("book fingerprint mismatch")
                pos = torch.arange(rec["length"],device=args.device)
                ids = torch.tensor(book["tokens"][:len(pos)],device=args.device)[None]
                with torch.no_grad():
                    e,_ = model.embed_inputs(ids,position_ids=pos)
                reference = None
            dev.append((corpus,i,collect(model,e,rec["seed"],rec["queries"],args.device,reference)))
        print("captured frozen training and held-out reads",flush=True)
        saved = {}
        for layer,block in enumerate(model.transformer.core_block):
            rows = {k:torch.stack([doc[layer][k] for doc in train]).to(args.device) for k in train[0][layer]}
            weight = block.attn.proj.weight.float()
            _,heads,_,dim = rows["q"].shape
            for arm in ARMS:
                torch.manual_seed(62755+layer)
                reader = Reader(arm,heads,dim).to(args.device)
                fit(reader,rows,weight,layer,write)
                evaluate(reader,dev,layer,weight,expected,write)
                saved[f"{layer}.{arm}"] = reader.cpu().state_dict()
            print("scored physical layer",layer,flush=True)
            del rows
        torch.save(saved,args.outdir/"readers.pt")
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","cache","manifest","audit","books","outdir"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
