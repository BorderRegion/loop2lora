"""Fit joint nonlinear measurements on ordinary Q4 depths six to eight relative to five."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from scipy.linalg import solve

from candidate_margins import FourBit
from causal_control import REV
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from sampled_core import CELLS, GROUPS, HEADS, RANK, WIDTH, axes, column_map, dual, encode, indices, modules, sample_doc, teacher


def gram(delta):
    delta = delta.reshape(-1,GROUPS,WIDTH).transpose(0,1)
    return delta.transpose(1,2)@delta


def collect_basis(model,records,root):
    pairs = modules(model)
    aggregates = [(torch.zeros(GROUPS,WIDTH,WIDTH,device="musa"),torch.zeros(GROUPS,WIDTH,WIDTH,device="musa"),
                   torch.zeros(b.in_features,device="musa")) for _,b in pairs]
    for rec in records:
        d = sample_doc(root,rec)
        freq = model.freqs_cis[:,:rec["positions"]]
        anchor = teacher(model,d,5,freq)
        for t in (6,7,8):
            for old,b,(gx,gy,power) in zip(anchor,teacher(model,d,t,freq),aggregates,strict=True):
                gx += gram(b.x.float()-old.x.float())
                gy += gram(b.write.float()-old.write.float())
                power += (b.response.float()-old.response.float()).square().sum((0,1))
    fitted,report = [],[]
    for site,((gx,gy,power),(_,out)) in enumerate(zip(aggregates,pairs,strict=True)):
        u,ex = axes(gx)
        v,ey = axes(gy)
        energy = power*out.weight.float().square().sum(0)
        energy = energy if site%2 else energy.reshape(GROUPS,WIDTH).sum(1)
        values = energy.cpu().double().numpy()
        chosen = np.sort(np.lexsort((np.arange(len(values)),-values))[:CELLS if site%2 else HEADS])
        fitted.append(dict(u=u,v=v,index=torch.tensor(chosen)))
        report.append(dict(site=site,input_fraction=ex,output_fraction=ey,selected_energy=float(values[chosen].sum()/values.sum())))
    return fitted,report


def collect_maps(model,records,root,fitted,report):
    pairs = modules(model)
    setups = []
    for site,((_,out),bank) in enumerate(zip(pairs,fitted,strict=True)):
        index = indices(site,bank["index"],"musa")
        analysis = dual(bank["v"].to("musa"))
        baseline = column_map(out.weight,index,analysis)
        n = len(index)
        setups.append((index,analysis,baseline,torch.zeros(n,n,device="musa"),torch.zeros(n,RANK,device="musa")))
    count = 0
    for rec in records:
        d = sample_doc(root,rec)
        freq = model.freqs_cis[:,:rec["positions"]]
        anchor = teacher(model,d,5,freq)
        for t in (6,7,8):
            for base,b,(index,v,_,xx,xy) in zip(anchor,teacher(model,d,t,freq),setups,strict=True):
                x = (b.response.index_select(-1,index).float()-base.response.index_select(-1,index).float())[0]
                y = encode(b.write.float()-base.write.float(),v)[0]
                xx += x.T@x
                xy += x.T@y
            count += rec["positions"]
    if count!=23040:
        raise ValueError("Incomplete calibration samples")
    for bank,(_,_,baseline,xx,xy),log in zip(fitted,setups,report,strict=True):
        g = xx.cpu().double().numpy()/count
        std = np.sqrt(np.maximum(g.diagonal(),1e-16))
        g /= std[:,None]*std[None,:]
        rhs = xy.cpu().double().numpy()/count/std[:,None]
        rhs += .05*std[:,None]*baseline.cpu().double().numpy().T
        g.flat[::len(g)+1] += .05
        coef = solve(g,rhs,assume_a="pos",check_finite=True)
        log["normal_equation_relative"] = float(np.linalg.norm(g@coef-rhs)/np.linalg.norm(rhs))
        log["rms_range"] = [float(std.min()),float(std.max())]
        bank["fit"] = torch.from_numpy((coef/std[:,None]).T.copy()).bfloat16()


@torch.inference_mode()
def main(args):
    start = perf_counter()
    cap = read(args.capture)
    records = [r for r in cap if r.get("domain")=="fit"]
    if cap[0]["revision"]!=REV or cap[-1]["positions"]!=12032 or len(records)!=96:
        raise ValueError("Different stock model or calibration split")
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    four = FourBit(model)
    with four.apply():
        fitted,metrics = collect_basis(model,records,args.scratch)
        sync("musa")
        split = perf_counter()-start
        if split>145 or torch.musa.max_memory_allocated()>30*2**30:
            raise RuntimeError("Insufficient registered budget for the second calibration pass")
        collect_maps(model,records,args.scratch,fitted,metrics)
    dest = args.out/"weights.pt"
    with dest.open("xb") as f:
        torch.save(fitted,f)
    sync("musa")
    elapsed = perf_counter()-start
    peak = torch.musa.max_memory_allocated()
    if elapsed>205 or peak>30*2**30 or dest.stat().st_size>18*2**20:
        raise RuntimeError("Calibration resource limit exceeded")
    files = (args.capture,args.protocol,args.preflight,Path(__file__),Path(__file__).with_name("sampled_core.py"))
    result = dict(revision=REV,wiki_revision=cap[0]["wiki_revision"],train_sha=cap[0]["train_sha"],test_sha=cap[0]["test_sha"],
                  pg_sha=cap[0]["pg_sha"],torch=str(torch.__version__),transformers=transformers.__version__,
                  card=torch.musa.get_device_name(),train_docs=len(records),positions=7680,depth_pairs=23040,
                  tokens=[r["token_sha"] for r in records],metrics=metrics,weights_sha=digest(dest),bytes=dest.stat().st_size,
                  first_pass_seconds=split,seconds=elapsed,peak_bytes=peak,hashes={str(p):digest(p) for p in files})
    with (args.out/"fit.json").open("x") as f:
        print(json.dumps(result,indent=2,allow_nan=False),file=f)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","scratch","protocol","preflight","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
