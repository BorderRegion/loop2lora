"""Check BLAS Gram columns and sampled primal equations of the actual half-precision entry weights."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from causal_control import REV, TRAIN_HASH
from huginn_runtime import article_panel, load_model, step
from logit_direction import digest, read
from middle_entry import initialize
from midpoint_response_fit import RIDGE


@torch.inference_mode()
def audit(args):
    start = perf_counter()
    original = read(args.raw)
    if (original[0]["revision"]!=REV or digest(args.train)!=TRAIN_HASH or
            digest(args.weights)!=original[1]["weights_sha256"] or original[-1].get("positions")!=2048):
        raise ValueError("fit or calibration changed")
    model,tok = load_model(args.assets/"huginn","musa")
    panel = article_panel(args.train,tok,96,16,62020)
    if [m for m,_ in panel]!=original[0]["train_documents"]:
        raise ValueError("calibration IDs differ")
    collect = {str(i):[] for i in range(5)}
    collect["e"] = []
    for i,(_,cpu) in enumerate(panel):
        e,h,freq = initialize(model,cpu,206200+i,"musa")
        collect["e"].append(e[0].float().cpu().numpy())
        collect["0"].append(h[0].float().cpu().numpy())
        for d in range(1,5):
            h = step(model,h,e,freq,d)
            collect[str(d)].append(h[0].float().cpu().numpy())
    states = {k:np.concatenate(x) for k,x in collect.items()}
    n,d = states["e"].shape
    sample = [0,317,981,1535]
    chan = np.linspace(0,d-1,11,dtype=int)
    axis = [0,2,6,11,17,20,26,31]
    result = {}
    with np.load(args.weights,allow_pickle=False) as pack:
        for p in range(3):
            names = (str(p),"e")
            w = {k:pack[f"{p}_{k}"].astype(np.float64) for k in ("weights","basis","gain","mean","scale","bias")}
            y = states[str(p+2)].astype(np.float64)-states[str(p)]-w["bias"]
            matched,fp32 = np.zeros((n,len(sample))),np.zeros((n,len(sample)))
            prediction = np.zeros((n,len(axis)))
            observed = []
            for i,name in enumerate(names):
                z = states[name]-states[name].mean(0,dtype=np.float64).astype(np.float32)
                scale = np.sqrt(np.einsum("nd,nd->d",z,z)/n).clip(1e-5)
                z = z/scale
                fp32 += z@z[sample].T/(2*d)
                zd = z.astype(np.float64)
                matched += np.einsum("nd,jd->nj",zd,zd[sample],optimize=False)/(2*d)
                x = (states[name].astype(np.float64)-w["mean"][i])/w["scale"][i]
                observed.append(x[:,chan])
                y -= x*w["gain"][i]
                prediction += np.einsum("nd,dk->nk",x,w["weights"][i][:,axis],optimize=False)
            target = np.einsum("nd,dk->nk",y,w["basis"][:,axis],optimize=False)
            norms = []
            for i,x in enumerate(observed):
                reg = 2*d*RIDGE*w["weights"][i][chan][:,axis]
                rhs = np.einsum("nj,nk->jk",x,target,optimize=False)
                lhs = np.einsum("nj,nk->jk",x,prediction,optimize=False)+reg
                norms.append(float(np.linalg.norm(lhs-rhs)/np.linalg.norm(rhs)))
            error = float(np.linalg.norm(fp32-matched)/np.linalg.norm(matched))
            if not np.isfinite([error,*norms]).all():
                raise ValueError("nonfinite audit")
            result[str(p)] = dict(gram_column_relative=error,half_weight_primal_relative=norms)
    return dict(revision=REV,raw_sha256=digest(args.raw),weights_sha256=digest(args.weights),
                audit_protocol_sha256=digest(args.protocol),sample_columns=sample,input_channels=chan.tolist(),
                target_axes=axis,rows=n,results=result,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","raw","weights","protocol","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    with args.out.open("x") as out:
        json.dump(audit(args),out,indent=2,allow_nan=False)
        out.write("\n")
