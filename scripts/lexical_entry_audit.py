"""Independently check selected primal equations and Gram columns against the stored lexical fit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from causal_control import TRAIN_HASH
from huginn_runtime import article_panel,load_model,step
from lexical_entry import FEATURES,table_rows
from logit_direction import digest,read
from middle_entry import initialize
from midpoint_response_fit import RIDGE


@torch.inference_mode()
def audit(args):
    start=perf_counter()
    raw,ref=read(args.raw),read(args.reference)
    if (digest(args.train)!=TRAIN_HASH or raw[2]["weights_sha256"]!=digest(args.weights)
            or raw[0]["reference_sha256"]!=digest(args.reference)):
        raise ValueError("audit inputs differ")
    model,tok=load_model(args.assets/"huginn","musa")
    train=article_panel(args.train,tok,96,16,62020)
    if [doc for doc,_ in train]!=raw[0]["train_documents"]:
        raise ValueError("calibration changed")
    test=[torch.tensor(r["inputs"]) for r in ref if r["kind"]=="document"]
    lookup,tab=table_rows(model,[cpu for _,cpu in train]+test,"musa")
    if tab["row_sha256"]!=raw[1]["row_sha256"]:
        raise ValueError("lexical states differ")
    collect={n:[] for n in ("initial","prelude","lex","sham","third")}
    for i,(_,cpu) in enumerate(train):
        e,h0,freq=initialize(model,cpu,206200+i,"musa")
        h=h0
        for d in range(1,4):
            h=step(model,h,e,freq,d)
        _,lex,sham=lookup(cpu)
        for n,v in zip(collect,(h0,e,lex,sham,h),strict=True):
            collect[n].append(v[0].float().cpu().numpy())
    states={n:np.concatenate(items) for n,items in collect.items()}
    n,d=states["third"].shape
    columns=[0,317,981,1535]
    chan=np.linspace(0,d-1,11,dtype=int)
    axes=[0,2,6,11,17,20,26,31]
    result={}
    with np.load(args.weights,allow_pickle=False) as f:
        for arm,names in FEATURES.items():
            w={field:f[f"{arm}_{field}"].astype(np.float64) for field in ("weights","basis","gain","mean","scale","bias")}
            y=states["third"].astype(np.float64)-states["initial"]-w["bias"]
            exact,fp32=np.zeros((n,len(columns))),np.zeros((n,len(columns)))
            prediction=np.zeros((n,len(axes)))
            observed=[]
            for i,name in enumerate(names):
                c=states[name]-states[name].mean(0,dtype=np.float64).astype(np.float32)
                c=c/np.sqrt(np.einsum("nd,nd->d",c,c)/n).clip(1e-5)
                z=c.astype(np.float64)
                exact+=np.einsum("nd,jd->nj",z,z[columns],optimize=False)/(d*len(names))
                fp32+=c@c[columns].T/(d*len(names))
                z=(states[name].astype(np.float64)-w["mean"][i])/w["scale"][i]
                observed.append(z[:,chan])
                y-=z*w["gain"][i]
                prediction+=np.einsum("nd,dk->nk",z,w["weights"][i][:,axes],optimize=False)
            target=np.einsum("nd,dk->nk",y,w["basis"][:,axes],optimize=False)
            primal=[]
            for i,x in enumerate(observed):
                rhs=x.T@target
                lhs=x.T@prediction+(d*len(names)*RIDGE)*w["weights"][i][chan][:,axes]
                primal.append(float(np.linalg.norm(lhs-rhs)/np.linalg.norm(rhs)))
            error=float(np.linalg.norm(fp32-exact)/np.linalg.norm(exact))
            if not np.isfinite([error,*primal]).all() or error>.001 or max(primal)>.003:
                raise ValueError(f"independent equation check failed {arm}: {error}, {primal}")
            result[arm]=dict(gram_columns=error,primal=primal)
    return dict(results=result,rows=n,columns=columns,channels=chan.tolist(),axes=axes,revision=raw[0]["revision"],
                row_sha256=tab["row_sha256"],raw_sha256=digest(args.raw),weights_sha256=digest(args.weights),
                protocol_sha256=digest(args.protocol),seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","reference","raw","weights","protocol","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    value=audit(args)
    with args.out.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")
