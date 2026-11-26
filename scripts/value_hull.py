"""Bracket the output error of every simplex routing over a frozen recurrent value bank."""

import argparse
import json
from math import sqrt
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from causal_control import REV
from evaluate import read_row
from huginn_runtime import initial,load_model,step


def cat_heads(z):
    return z.transpose(0,1).flatten(1)


def support(w,values,weight,mask):
    heads,_,dim = values.shape
    pulled = (w@weight).reshape(len(w),heads,dim).transpose(0,1)
    products = pulled @ values.transpose(1,2)
    return products.masked_fill(mask[None],-torch.inf).amax(-1).sum(0)


def certify(values,mask,target,weight,p,w,baseline,routed):
    # Witnesses come from the search. Recalculate both inequalities independently in float64.
    v,target,weight,p,w,baseline,routed = [t.cpu().double() for t in
                                          (values,target,weight,p,w,baseline,routed)]
    mask = mask.cpu()
    def normalize(coeff):
        coeff = coeff.masked_fill(mask[None],0.).clamp_min(0.)
        return coeff/coeff.sum(-1,keepdim=True)
    def energy(coeff):
        z = cat_heads(normalize(coeff)@v)
        return ((z@weight.T-y)**2).sum(-1)
    y = cat_heads(target)@weight.T
    separation = (w*y).sum(-1)-support(w,v,weight,mask)
    lower = separation.clamp_min(0.).square()/w.square().sum(-1).clamp_min(1e-100)
    base,route,upper = energy(baseline),energy(routed),energy(p)
    upper = torch.minimum(upper,torch.minimum(base,route))
    if (lower-upper > 1e-8*(1+base)).any():
        raise ValueError("primal-dual inequality violated")
    return dict(baseline=base,teacher_routing=route,distance_lower=lower,distance_upper=upper)


def bounds(values,mask,target,weight,base,route,iterations,weight_cpu):
    # Shapes are heads x historical keys x head width, and heads x query rows x head width.
    h,_,dim = values.shape
    actual = cat_heads(target)@weight.T
    z_base,z_route = base@values,route@values
    err0 = (cat_heads(z_base)@weight.T-actual).square().sum(-1)
    err1 = (cat_heads(z_route)@weight.T-actual).square().sum(-1)
    choice = (err1<err0)[None,:,None]
    p = torch.where(choice,route,base)
    z = torch.where(choice,z_route,z_base)
    best_lower = torch.full_like(err0,-1.)
    witness = torch.zeros_like(actual)
    for _ in range(iterations):
        residual = cat_heads(z)@weight.T-actual
        grad = (residual@weight).reshape(len(actual),h,dim).transpose(0,1)
        costs = (grad @ values.transpose(1,2)).masked_fill(mask[None],torch.inf)
        which = costs.argmin(-1,keepdim=True)
        atom = values.gather(1,which.expand(-1,-1,dim))
        direction = cat_heads(atom-z)@weight.T
        distance = residual.square().sum(-1)
        gap = -(residual*direction).sum(-1)
        bound = (distance-gap).clamp_min(0).square()/distance.clamp_min(1e-30)
        witness = torch.where((bound>best_lower)[:,None],-residual,witness)
        best_lower = torch.maximum(best_lower,bound)
        frac = (gap/direction.square().sum(-1).clamp_min(1e-30)).clamp(0,1)[None,:,None]
        z = z+frac*(atom-z)
        p = p*(1-frac)
        p.scatter_add_(2,which,frac.expand_as(which).to(p.dtype))
    return certify(values,mask,target,weight_cpu,p,witness,base,route)


def check_line_segment():
    v = torch.tensor([[[0.,0.],[1.,0.]]],dtype=torch.float64)
    target = torch.tensor([[[.7,1.],[.25,-.3]]],dtype=torch.float64)
    weight = torch.tensor([[1.9,.2],[.4,1.3]],dtype=torch.float64)
    mask = torch.tensor([[False,True],[False,False]])
    base = torch.tensor([[[1.,0.],[.4,.6]]],dtype=torch.float64)
    res = bounds(v,mask,target,weight,base,base,5,weight)
    y = target[0]@weight.T
    edge = v[0,1]@weight.T
    coeff = ((y@edge)/edge.square().sum()).clamp(0,1)
    coeff[0] = 0
    exact = (y-coeff[:,None]*edge).square().sum(-1)
    err = max(float((res[k]-exact).abs().max()) for k in ("distance_lower","distance_upper"))
    if err > 1e-10:
        raise ValueError("closed-form distance check failed")
    return err


class Capture:
    def __init__(self,positions):
        self.indices = positions
        self.attention = F.scaled_dot_product_attention
        self.records = {}

    def observe(self,q,k,v,*args,**kwargs):
        y = self.attention(q,k,v,*args,**kwargs)
        if self.depth in (3,4,6,8):
            p = q[0,:,self.indices].float()@k[0].float().transpose(1,2)/sqrt(q.shape[-1])
            mask = torch.arange(k.shape[2],device=q.device)[None,:]>self.indices[:,None]
            routing = p.masked_fill(mask[None],-torch.inf).softmax(-1)
            self.records[self.depth,self.layer] = v[0],routing,y[0,:,self.indices]
        self.layer += 1
        return y


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    line_err = check_line_segment()
    model,_ = load_model(args.assets/"huginn",args.device)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("unverified wiki panel")
    docs = []
    for entry in [r for r in panel if r.get("partition")=="evaluation"][:8]:
        idx = entry["i"]
        row = read_row(args.scratch,idx)
        docs.append(("wiki",idx,row["e"][None],panel[0]["seed"]+idx,row["h8"],entry["sha256"]))
    for i,rec in enumerate(json.loads(args.books.read_text())["records"][:4]):
        ids = torch.tensor(rec["tokens"][:256],device=args.device)[None]
        pos = torch.arange(256,device=args.device)
        e,_ = model.embed_inputs(ids,position_ids=pos)
        docs.append(("pg19",i,e.cpu(),610211+i,None,rec["sha256"]))
    weights = [b.attn.proj.weight.float() for b in model.transformer.core_block]
    audits = [w.cpu().double() for w in weights]
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,line_segment_error=line_err,iterations=64,query_rows=16,
              torch=str(torch.__version__),objective="squared distance after frozen W_O")
        for corpus,i,e,seed,expected,sha in docs:
            e = e.to(args.device)
            length = e.shape[1]
            rng = random.Random(62600+i+(0 if corpus=="wiki" else 1000))
            picked = [rng.randrange(j*length//16,(j+1)*length//16) for j in range(16)]
            positions = torch.tensor(picked,device=args.device)
            mask = torch.arange(length,device=args.device)[None,:]>positions[:,None]
            cap = Capture(positions)
            h = initial(model,e,seed)
            freq = model.freqs_cis[:,:length]
            with patch.object(F,"scaled_dot_product_attention",cap.observe):
                for t in range(1,9):
                    cap.depth,cap.layer = t,0
                    h = step(model,h,e,freq,t)
                    if cap.layer != 4:
                        raise ValueError("unexpected number of physical attention reads")
            if expected is not None and not torch.equal(h[0].cpu(),expected):
                raise ValueError("capturing changed the teacher trajectory")
            write(kind="document",corpus=corpus,i=i,sha256=sha,length=length,queries=picked,seed=seed)
            for layer,(weight,cpu) in enumerate(zip(weights,audits)):
                old,base,actual_old = cap.records[4,layer]
                old = old.float()
                earlier = cap.records[3,layer][0].float()
                for future in (6,8):
                    _,route,target = cap.records[future,layer]
                    target = target.float()
                    drift = (cat_heads(base@old-target)@weight.T).square().sum().item()
                    rounding = (cat_heads(base@old-actual_old.float())@weight.T).square().sum().item()
                    for name in ("four","three_and_four"):
                        if name == "four":
                            vs,blocked,p0,p1 = old,mask,base,route
                        else:
                            vs = torch.cat((old,earlier),dim=1)
                            blocked = torch.cat((mask,mask),dim=1)
                            p0 = F.pad(base,(0,length))
                            p1 = F.pad(route,(0,length))
                        certified = bounds(vs,blocked,target,weight,p0,p1,64,cpu)
                        write(kind="hull",i=i,corpus=corpus,layer=layer,future=future,bank=name,
                              baseline_rounding_fraction=rounding/max(drift,1e-20),
                              **{k:v.tolist() for k,v in certified.items()})
            print("certified",corpus,i,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","books","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
