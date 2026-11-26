"""Fit fixed-point-preserving depth maps on shallow KV and test synthetic prompt writes."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from depth_planes import RecordPrompt, ReadPrompt, compute
from evaluate import metrics, read_row
from huginn_runtime import initial, load_model


def planes(record, layer, which, depth, start=1):
    # Head x (position, channel) x recurrent depth, in token-local RoPE coordinates.
    values = [record.planes[2+4*(t-1)+layer][which][0] for t in range(start,start+depth)]
    return torch.stack(values,-1).flatten(1,2).float()


def calibrate(model, rows, seed, pos, freq, depth, full):
    stats = {}
    for i, row in rows:
        e = row["e"][None].to(freq.device)
        rec = RecordPrompt(len(pos))
        compute(model,e,initial(model,e,seed+i),freq,pos,full,rec)
        for l in range(4):
            for kind in range(2):
                obs = planes(rec,l,kind,depth)
                target = planes(rec,l,kind,depth,full-depth+1)
                x = obs[:,:,:-1] - obs[:,:,-1:]
                y = target - obs[:,:,-1:]
                g, h = x.transpose(1,2)@x, x.transpose(1,2)@y
                if (l,kind) in stats:
                    stats[l,kind][0].add_(g)
                    stats[l,kind][1].add_(h)
                else:
                    stats[l,kind] = g,h
    weights = {}
    for key,(g,h) in stats.items():
        g,h = g.cpu(),h.cpu()
        diag = g.diagonal(dim1=1,dim2=2)
        rel = diag[:,:,None] - 2*h
        scores = torch.cat((rel,torch.zeros_like(rel[:,:1])),1)
        best = F.one_hot(scores.argmin(1),depth).transpose(1,2).float()
        diag.add_(.01*diag.mean(1,keepdim=True).clamp_min(1e-12))
        fitted = torch.linalg.solve(g,h)
        fitted = torch.cat((fitted,1-fitted.sum(1,keepdim=True)),1)
        weights[key] = dict(gather=best,fit=fitted)
    return weights


def bank(source, weights, arm, depth):
    dest=RecordPrompt(source.prefix)
    for k,v in source.planes.items():
        if k<2:
            dest.planes[k]=v
    for l in range(4):
        output=[]
        for kind in range(2):
            native=source.planes[2+l][kind]
            head,positions,channels=native.shape[1:]
            x=planes(source,l,kind,depth)
            if arm=="terminal":
                out=x[:,:,-1:].expand(-1,-1,depth)
            elif arm=="late_half":
                order=[depth//2+t//2 for t in range(depth)]
                out=x[:,:,order]
            else:
                method="gather" if arm=="gather" or (arm=="value_fit" and kind==0) else "fit"
                out=x @ weights[l,kind][method].to(x)
            output.append(out.reshape(head,positions,channels,depth).to(native.dtype))
        for t in range(depth):
            dest.planes[2+4*t+l]=tuple(v[...,t].unsqueeze(0).contiguous() for v in output)
    return dest


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    model, _=load_model(args.assets/"huginn",args.device)
    panel=[json.loads(l) for l in args.panel.read_text().splitlines()]
    train=[r["i"] for r in panel if r.get("partition")=="calibration"]
    test=[r["i"] for r in panel if r.get("partition")=="evaluation"]
    seed=panel[0]["seed"]
    pos=torch.arange(panel[0]["length"],device=args.device)
    freq=model.freqs_cis.index_select(1,pos)
    d,full,p=args.depth,16,args.prefix
    weights=calibrate(model,((i,read_row(args.scratch,i)) for i in train),seed,pos,freq,d,full)
    torch.save(weights,args.weights)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",depth=d,full=full,prefix=p,constants=sum(v["fit"].numel() for v in weights.values()),
              max_sum_error=max((v["fit"].sum(1)-1).abs().max().item() for v in weights.values()))
        for i in test:
            row=read_row(args.scratch,i)
            e=row["e"][None].to(args.device)
            first=initial(model,e,seed+i)
            deep, shallow=RecordPrompt(p),RecordPrompt(p)
            _,teacher=compute(model,e,first,freq,pos,full,deep)
            _,native=compute(model,e,first,freq,pos,d,shallow)
            labels=row["ids"][p+1:].to(args.device)
            write(kind="article",i=i,arm="native",**metrics(native[:,p:],teacher[:,p:],labels))
            for arm in ("terminal","late_half","gather","value_fit","fit","oracle"):
                if arm=="oracle":
                    source=RecordPrompt(p)
                    source.planes={k:deep.planes[k+4*(full-d)] if k>=2 else v for k,v in shallow.planes.items()}
                else:
                    source=bank(shallow,weights,arm,d)
                _,pred=compute(model,e,first,freq,pos,d,ReadPrompt(source,"first","first",d,d))
                write(kind="article",i=i,arm=arm,**metrics(pred[:,p:],teacher[:,p:],labels))
        write(kind="complete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","weights","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--depth",type=int,default=8)
    p.add_argument("--prefix",type=int,default=64)
    main(p.parse_args())
