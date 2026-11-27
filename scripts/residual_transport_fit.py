"""Calibrate four physical normalization bins and two source coefficients per control."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from candidate_margins import FourBit
from causal_control import REV
from future_step_fit import token_kl
from future_step_model import document
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from residual_transport import Transport, at_anchors, fingerprint, scores


ARMS = ("physical","sign","sources")


def fisher_document(model,bank,x,arm,at):
    freq = model.freqs_cis[:,:x["h5"].shape[1]]
    base = bank.base(x,arm)
    lp = scores(model,base.bfloat16(),freq,at).log_softmax(-1)
    teacher = model.lm_head(x["y8"][0,at]).float().log_softmax(-1)
    prob = lp.exp()
    deriv = []
    for j in range(2):
        delta = np.zeros(2)
        delta[j] = .125
        pred = [scores(model,bank.candidate(x,arm,sign*delta,base),freq,at) for sign in (1,-1)]
        raw = (pred[0]-pred[1])/.25
        deriv.append(raw-(raw*prob).sum(-1,keepdim=True))
    jac = torch.stack(deriv,dim=-1).reshape(-1,2)
    g = jac.T@(prob-teacher.exp()).reshape(-1)
    hess = jac.T@(jac*prob.reshape(-1,1))
    return g.cpu().double().numpy(),hess.cpu().double().numpy(),float(token_kl(teacher,lp).sum())


def valid(model,bank,records,arm,coeff):
    totals = np.zeros(3)
    for x in records:
        freq = model.freqs_cis[:,:x["h5"].shape[1]]
        ref = model.lm_head(x["y8"][0]).float().log_softmax(-1)
        base = bank.base(x,arm)
        for j,scale in enumerate((0.,.5,1.)):
            h = bank.candidate(x,arm,coeff*scale,base)
            totals[j] += float(token_kl(ref,scores(model,h,freq).log_softmax(-1)).sum())
    return totals/768.


@torch.inference_mode()
def main(args):
    start = perf_counter()
    cap = read(args.capture)
    if cap[0]["revision"]!=REV or cap[-1]["positions"]!=12032:
        raise ValueError("Different stock trajectory")
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    four = FourBit(model)
    train,validation = [],[]
    files = [args.capture,args.preflight,args.protocol,Path(__file__),Path(__file__).with_name("residual_transport.py")]
    metadata = dict(revision=REV,wiki_revision=cap[0]["wiki_revision"],train_sha=cap[0]["train_sha"],
                    test_sha=cap[0]["test_sha"],pg_sha=cap[0]["pg_sha"],card=torch.musa.get_device_name(),
                    torch=str(torch.__version__),transformers=transformers.__version__,hashes={str(p):digest(p) for p in files})
    docs = [r for r in cap[1:-1] if r["domain"] in ("fit","validation")]
    article = {d:{r["meta"]["article"] for r in docs if r["domain"]==d} for d in ("fit","validation")}
    if len(docs)!=108 or article["fit"]&article["validation"]:
        raise ValueError("Fitting and validation must use separated articles")
    with (args.out/"calibration.jsonl").open("x",buffering=1) as log, four.apply():
        def emit(**r):
            log.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",**metadata)
        for r in docs:
            data = {k:v[None].to("musa") for k,v in document(args.scratch,r,("e","h4","h5","y8")).items()}
            _,x = at_anchors(model,data,r["seed"],model.freqs_cis[:,:r["positions"]])
            x["y8"] = data["y8"]
            (train if r["domain"]=="fit" else validation).append(x)
            emit(kind="document",domain=r["domain"],i=r["i"],positions=r["positions"],token_sha=r["token_sha"],
                 s_range=[float(x["s"].min()),float(x["s"].max())])
        s = torch.cat([x["s"].flatten() for x in train]).cpu().numpy()
        centers = np.quantile(s,[.125,.375,.625,.875]).astype(np.float32).tolist()
        if len(s)!=7680 or min(centers)<=0 or len(set(centers))!=4:
            raise ValueError("Degenerate normalization bins")
        bank = Transport(model,centers)
        for x in train+validation:
            x["ids"] = bank.ids(x["s"])
        bank_sha = [[fingerprint(w) for w in pair] for pair in bank.banks]
        fits = {}
        for arm in ARMS:
            gradient,curvature,loss,count = np.zeros(2),np.zeros((2,2)),0.,0
            for i,x in enumerate(train):
                at = torch.arange(i%4,80,4,device="musa")
                g,h,kl = fisher_document(model,bank,x,arm,at)
                gradient += g
                curvature += h
                loss += kl
                count += len(at)
            grad = gradient/count
            fish = (curvature+curvature.T)/(2*count)
            ridge = .02*np.trace(fish)/2
            coef = np.linalg.solve(fish+max(ridge,1e-10)*np.eye(2),-grad)
            coef /= max(1.,np.abs(coef).max()/2.)
            validation_kl = valid(model,bank,validation,arm,coef)
            selected = (0.,.5,1.)[int(validation_kl.argmin())]
            fits[arm] = dict(coeff=(selected*coef).tolist(),unscaled=coef.tolist(),selected_scale=selected,
                             validation_kl=validation_kl.tolist(),initial_train_kl=loss/count,
                             gradient=grad.tolist(),fisher=fish.tolist(),ridge=ridge)
            emit(kind="fit",arm=arm,**fits[arm],elapsed=perf_counter()-start)
            if torch.musa.max_memory_allocated()>30*2**30 or perf_counter()-start>150:
                raise RuntimeError("Calibration exceeded its registered resource limit")
        sync("musa")
        report = dict(**metadata,centers=centers,bank_sha=bank_sha,fits=fits,training_positions=len(s),
                      fisher_positions=count,validation_positions=768,peak_bytes=torch.musa.max_memory_allocated(),
                      seconds=perf_counter()-start)
        path = args.out/"calibration.json"
        with path.open("x") as f:
            print(json.dumps(report,indent=2,allow_nan=False),file=f)
        emit(kind="complete",calibration_sha=digest(path),seconds=report["seconds"],peak=report["peak_bytes"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","scratch","protocol","preflight","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
