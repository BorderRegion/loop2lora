"""Measure low-dimensional task controllability inside the frozen recurrent map."""

import argparse
import json
from math import sqrt
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step
from return_head import coda


SITES = ("terminal", "impulse", "persistent")


def adjusted(h, control):
    return (h.float()+control).to(h.dtype)


def drive(model, site, e, h1, h4, freq, control):
    if site == "terminal":
        return adjusted(h4, control)
    h = h1
    for t in (2, 3, 4):
        if site == "persistent" or t == 2:
            h = adjusted(h, control)
        h = step(model, h, e, freq, t)
    return h


@torch.no_grad()
def prepare(model, row, seed, freq):
    e = row["e"][None].to(freq.device)
    h1 = step(model, initial(model,e,seed), e, freq, 1)
    h4 = row["h4"][None].to(e)
    ref = coda(model,row["h8"][None].to(e),freq).log_softmax(-1)
    return e, h1, h4, ref


def task_loss(logp, target, probs):
    return (probs*(target-logp)).sum(-1).mean()


def fit_sites(model, args, src, freq, seed, train, write):
    gradients = {site: [] for site in SITES}
    for j, i in enumerate(train):
        row = read_row(src,i)
        e, h1, h4, ref = prepare(model,row,seed+i,freq)
        prob = ref.exp()
        for site in SITES:
            control = torch.zeros_like(e, dtype=torch.float32, requires_grad=True)
            h = drive(model,site,e,h1,h4,freq,control)
            if j == 0 and not torch.equal(h,h4):
                raise RuntimeError("zero control differs from the captured native four")
            pred = coda(model,h,freq).log_softmax(-1)
            loss = task_loss(pred,ref,prob)
            grad = torch.autograd.grad(loss*e.shape[1],control)[0][0].detach().cpu()
            gradients[site].append(F.normalize(grad,dim=-1))
    bases = {}
    for site in SITES:
        x = torch.cat(gradients.pop(site))
        torch.manual_seed(119)
        _, _, directions = torch.pca_lowrank(x,q=args.rank+8,center=False,niter=3)
        basis = directions[:,:args.rank].contiguous()
        coverage = (x@basis).square().sum()/x.square().sum()
        write(kind="calibration",site=site,gradient_energy=float(coverage))
        bases[site] = basis
    torch.save(bases,args.bases)
    return {site: b.to(freq.device) for site,b in bases.items()}


def optimize_control(model, site, e, h1, h4, ref, freq, basis, args):
    coeff = torch.zeros((*e.shape[:2],args.rank),device=e.device,requires_grad=True)
    optimizer = torch.optim.Adam([coeff],lr=args.lr,foreach=False)
    scale = sqrt(e.shape[-1]/args.rank)
    probs = ref.exp()
    best_kl, best, trace = float("inf"), None, []
    for j in range(args.steps+1):
        h = drive(model,site,e,h1,h4,freq,scale*(coeff@basis.T))
        logq = coda(model,h,freq).log_softmax(-1)
        loss = task_loss(logq,ref,probs)
        val = loss.detach().item()
        trace.append(val)
        if val < best_kl:
            best_kl, best = val, coeff.detach().clone()
        if j < args.steps:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        h = drive(model,site,e,h1,h4,freq,scale*(best@basis.T))
        pred = coda(model,h,freq).log_softmax(-1)
        return pred, trace, best.square().mean().sqrt().item()


def main(args):
    torch.set_num_threads(8)
    model, _ = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("incomplete reference")
    train = [r["i"] for r in panel if r.get("partition")=="calibration"]
    test = [r["i"] for r in panel if r.get("partition")=="evaluation"][:8]
    seed = panel[0]["seed"]
    pos = torch.arange(panel[0]["length"],device=args.device)
    freq = model.freqs_cis.index_select(1,pos)
    begin = perf_counter()
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",rank=args.rank,lr=args.lr,steps=args.steps,calibration=train,evaluation=test,
              zero_control="must equal native4",torch=str(torch.__version__))
        bases = fit_sites(model,args,args.scratch,freq,seed,train,write)
        print("fitted control bases",flush=True)
        for i in test:
            row = read_row(args.scratch,i)
            e,h1,h4,ref = prepare(model,row,seed+i,freq)
            labels = row["ids"][1:].to(e.device)
            with torch.no_grad():
                h6 = step(model,step(model,h4,e,freq,5),e,freq,6)
                for arm, state in (("native4",h4),("native6",h6)):
                    pred = coda(model,state,freq).log_softmax(-1)
                    write(kind="article",arm=arm,i=i,**metrics(pred,ref,labels))
            for site in SITES:
                pred, trace, rms = optimize_control(model,site,e,h1,h4,ref,freq,bases[site],args)
                write(kind="article",arm=site,i=i,trace=trace,control_rms=rms,**metrics(pred,ref,labels))
            print("scored",i,flush=True)
        write(kind="complete",seconds=perf_counter()-begin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("assets","scratch","panel","bases","output"):
        p.add_argument(n,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--rank",type=int,default=32)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--lr",type=float,default=.035)
    main(p.parse_args())
