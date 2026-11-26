"""Choose already accumulated memory groups using before-, within-, or after-Core global states."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from causal_control import REV,TRAIN_HASH
from conditional_read import Capture,GROUPS,Reader,unit
from evaluate import read_row
from huginn_runtime import initial,load_model,step


INPUTS = ("h3","heads","h4","h8_privileged")


@torch.no_grad()
def capture_doc(model,e,seed,picked,readers,reference,compact):
    device = model.lm_head.weight.device
    e = e.to(device)
    h = initial(model,e,seed)
    pos = torch.tensor(picked,device=device)
    capt = Capture(pos)
    states = {}
    with patch.object(F,"scaled_dot_product_attention",capt.observe):
        for t in range(1,9):
            capt.depth,capt.layer = t,0
            h = step(model,h,e,model.freqs_cis[:,:e.shape[1]],t)
            if t in (3,4,8):
                name = "h8_privileged" if t==8 else f"h{t}"
                states[name] = h[0,pos].cpu()
    if reference is not None and not torch.equal(h[0].cpu(),reference):
        raise ValueError("native hidden state mismatch")
    layers = []
    for reader,rec in zip(readers,capt.data,strict=True):
        p,v,q = [rec[k].to(device).float() for k in ("p","v","q")]
        o = p@v
        part = (1.5*(unit(v)@reader.split)).softmax(-1)
        membership = p.unsqueeze(-1)*part.unsqueeze(1)
        masses = membership.sum(-2)
        means = (membership.transpose(-1,-2)@v.unsqueeze(1))/masses.clamp_min(1e-30).unsqueeze(-1)
        gains = 5*(reader.bias+unit(q)@reader.from_q+unit(o)@reader.from_input).tanh()
        means = means.transpose(0,1).contiguous()
        output = o.transpose(0,1).contiguous()
        layers.append(dict(means=(means.to(torch.bfloat16) if compact else means).cpu(),
                           logmix=(masses.clamp_min(1e-30).log()+gains).transpose(0,1).contiguous().cpu(),
                           heads=output.flatten(1).to(torch.bfloat16).cpu(),base=output.cpu(),
                           target=rec["target"].transpose(0,1).contiguous(),**states))
    return layers


class Deferred(nn.Module):
    def __init__(self,center,scale,heads):
        super().__init__()
        self.register_buffer("center",center)
        self.register_buffer("scale",scale)
        self.net = nn.Sequential(nn.Linear(len(center),64),nn.SiLU(),nn.Linear(64,heads*GROUPS))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,logmix,means):
        features = ((x.float()-self.center)/self.scale).clamp(-12,12)
        adjust = 5*self.net(features).reshape_as(logmix).tanh()
        return ((logmix+adjust).softmax(-1).unsqueeze(-1)*means.float()).sum(-2)


def error(z,target,weight):
    return F.linear((z-target).flatten(1),weight).square().sum(-1)


def fit(kind,data,weight,write,layer):
    x,logmix,means = (data[k] for k in (kind,"logmix","means"))
    xf = x.float()
    torch.manual_seed(62950+layer)
    head = Deferred(xf.mean(0),xf.std(0).clamp_min(.001),means.shape[1]).to(x.device)
    target = data["target"].float()
    with torch.no_grad():
        raw = error(data["base"],target,weight)
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01,foreach=False)
    for epoch in range(3):
        gen = torch.Generator().manual_seed(62910+epoch)
        order = torch.randperm(len(x),generator=gen).to(x.device)
        total = x.new_zeros((),dtype=torch.float32)
        for ix in order.split(128):
            z = head(x[ix],logmix[ix],means[ix])
            loss_sum = error(z,target[ix],weight).sum()
            opt.zero_grad(set_to_none=True)
            (loss_sum/raw[ix].sum().clamp_min(1e-10)).backward()
            nn.utils.clip_grad_norm_(head.parameters(),2.)
            opt.step()
            total += loss_sum.detach()
        write(kind="fit",arm=kind,layer=layer,epoch=epoch+1,explained=float(1-total/raw.sum()))
    return head.eval()


@torch.no_grad()
def evaluate(head,kind,dev,layer,weight,previous,write):
    for corpus,i,layers in dev:
        rec = layers[layer]
        means,logmix,target,base = [rec[k].to(weight.device).float() for k in ("means","logmix","target","base")]
        if head is None:
            z = (logmix.softmax(-1).unsqueeze(-1)*means).sum(-2)
        else:
            z = head(rec[kind].to(weight.device),logmix,means)
        raw = error(base,target,weight).sum().item()
        err = error(z,target,weight).sum().item()
        old = previous[corpus,i,layer]
        if abs(raw/old["baseline"]-1) > .0002 or (head is None and abs(err/old["squared_error"]-1)>.0002):
            raise ValueError("fixed native and learned group reference mismatch")
        write(kind="readout",arm=kind,corpus=corpus,i=i,layer=layer,baseline=raw,squared_error=err)


def main(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    args.outdir.mkdir(exist_ok=True,parents=True)
    model,_ = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    audit = [json.loads(s) for s in args.audit.read_text().splitlines()]
    old = [json.loads(s) for s in (args.previous/"reads.jsonl").read_text().splitlines()]
    pack = torch.load(args.cache,map_location="cpu",weights_only=True)
    if (audit[-1]["kind"] != "complete" or old[-1]["kind"]!="complete" or pack["rev"]!=REV
        or pack["manifest"]!=json.loads(args.manifest.read_text())):
        raise ValueError("reference or training panel mismatch")
    expected = {(r["corpus"],r["i"],r["layer"]):r for r in old if r["kind"]=="readout" and r["arm"]=="feedback"}
    params = torch.load(args.previous/"readers.pt",map_location="cpu",weights_only=True)
    readers = []
    for l,block in enumerate(model.transformer.core_block):
        reader = Reader("feedback",block.attn.n_head,block.attn.head_dim)
        reader.load_state_dict(params[f"{l}.feedback"])
        readers.append(reader.to(args.device).eval().requires_grad_(False))
    books = json.loads(args.books.read_text())["records"]
    with (args.outdir/"deferred.jsonl").open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,train_sha256=TRAIN_HASH,inputs=INPUTS,width=64,train_queries=8192,
              epochs=3,groups=GROUPS,lr=.001,torch=str(torch.__version__))
        train = []
        for i,row in enumerate(pack["rows"]):
            rng = random.Random(62900+i)
            picked = [rng.randrange(j*3,(j+1)*3) for j in range(32)]
            train.append(capture_doc(model,row["e"][None],206200+i,picked,readers,row["h8"] if i==0 else None,True))
        del pack
        dev = []
        for r in [x for x in audit if x["kind"]=="document"]:
            corpus,i = r["corpus"],r["i"]
            if corpus == "wiki":
                row = read_row(args.scratch,i)
                e,h8 = row["e"][None],row["h8"]
            else:
                if books[i]["sha256"]!=r["sha256"]:
                    raise ValueError("book fingerprint mismatch")
                ids = torch.tensor(books[i]["tokens"][:r["length"]],device=args.device)[None]
                with torch.no_grad():
                    e,_ = model.embed_inputs(ids,position_ids=torch.arange(r["length"],device=args.device))
                h8 = None
            dev.append((corpus,i,capture_doc(model,e,r["seed"],r["queries"],readers,h8,False)))
        print("captured fixed groups and progress",flush=True)
        saved = {}
        for l,block in enumerate(model.transformer.core_block):
            data = {k:torch.cat([doc[l][k] for doc in train]).to(args.device) for k in train[0][l]}
            weight = block.attn.proj.weight.float()
            evaluate(None,"local",dev,l,weight,expected,write)
            for kind in INPUTS:
                head = fit(kind,data,weight,write,l)
                evaluate(head,kind,dev,l,weight,expected,write)
                saved[f"{l}.{kind}"] = head.cpu().state_dict()
            print("scored layer",l,flush=True)
            del data
        torch.save(saved,args.outdir/"predictors.pt")
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","cache","manifest","audit","books","previous","outdir"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
