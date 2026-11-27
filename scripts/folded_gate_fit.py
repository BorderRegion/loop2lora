"""Fit full-output-rank readouts of a frozen four-loop trajectory and audit the original vocabulary head."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor,cho_solve
import torch
from torch import nn
from torch.nn import functional as F

from huginn_runtime import load_model,sync
from logit_direction import digest,read


ARMS={"lens":"shallow","last":"last","temporal":"temporal"}


def unpack(x):
    return torch.from_numpy(x.view(np.int16)).view(torch.bfloat16).to("musa")


def load_data(records,scratch):
    groups={"fit":[],"validation":[],"held":[]}
    for r in records:
        path=scratch/r["file"]
        if digest(path)!=r["raw_sha256"]:
            raise ValueError("feature checksum changed")
        group=r["domain"] if r["domain"] in ("fit","validation") else "held"
        with np.load(path,allow_pickle=False) as f:
            doc={k:unpack(f[k]) for k in f.files if k!="target"}
            doc["target"]=torch.tensor(f["target"].astype(np.int64),device="musa")
        groups[group].append(doc)
    for k in ("fit","validation"):
        groups[k]={a:torch.cat([doc[a] for doc in groups[k]]) for a in groups[k][0]}
    return groups


@torch.no_grad()
def ridge(features,delta):
    x=features.float()
    center=x.mean(0)
    centered=x-center
    inverse=centered.square().mean(0).sqrt().clamp_min(1e-6).reciprocal()
    norm=(centered*inverse).bfloat16()
    x=norm.float()
    bias=delta.mean(0)
    n=len(x)
    gram=(x.T@x)/n
    gram.diagonal().add_(.25)
    right=(x.T@(delta-bias))/n
    factor=cho_factor(np.asfortranarray(gram.cpu().numpy()),overwrite_a=True,check_finite=False)
    solved=cho_solve(factor,np.asfortranarray(right.cpu().numpy()),overwrite_b=True,check_finite=False)
    matrix=torch.from_numpy(np.ascontiguousarray(solved.T)).to("musa")
    ids=torch.tensor([0,11,63,len(bias)-1],device="musa")
    error=float((gram@matrix[ids].T-right[:,ids]).norm()/right[:,ids].norm().clamp_min(1e-12))
    if error>.005 or not torch.isfinite(matrix).all():
        raise ValueError(f"unstable normal equations {error}")
    return center,inverse,norm,matrix,bias,error


def translate(norm,base,matrix,bias,step):
    if step==0:
        return base
    update=F.linear(norm,matrix.to(torch.bfloat16)).float()+bias
    return (base.float()+step*update).bfloat16()


@torch.no_grad()
def validation(head,x,data,matrix,bias,step):
    total=0.
    for i in range(0,len(x),128):
        sl=slice(i,i+128)
        teacher=head(data["teacher"][sl]).float().log_softmax(-1)
        corrected=translate(x[sl],data["shallow"][sl],matrix,bias,step)
        predicted=head(corrected).float().log_softmax(-1)
        total+=float((teacher.exp()*(teacher-predicted)).sum(-1).sum())
    return total/len(x)


def trained_arm(arm,data,head,emit):
    fit,valid=data["fit"],data["validation"]
    feature=ARMS[arm]
    center,inverse,x,matrix,bias,err=ridge(fit[feature],fit["teacher"].float()-fit["shallow"].float())
    v=((valid[feature].float()-center)*inverse).bfloat16()
    matrix,bias=nn.Parameter(matrix),nn.Parameter(bias)
    stages=[]
    best=None
    def assess(stage,options):
        nonlocal best
        for s in options:
            loss=validation(head,v,valid,matrix,bias,s)
            stages.append(dict(stage=stage,step=s,loss=loss))
            if best is None or loss<best[0]:
                best=(loss,stage,s,matrix.detach().bfloat16().clone(),bias.detach().clone())
    assess("ridge",(0.,.5,1.))
    opt=torch.optim.AdamW((matrix,bias),lr=.00005,weight_decay=.01,foreach=False)
    order=torch.randperm(len(x),generator=torch.Generator().manual_seed(185400)).to("musa")
    total=0.
    for ids in order.split(128):
        with torch.no_grad():
            teacher=head(fit["teacher"][ids]).float().log_softmax(-1)
        pred=head(translate(x[ids],fit["shallow"][ids],matrix,bias,1.)).float().log_softmax(-1)
        loss=(teacher.exp()*(teacher-pred)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total+=float(loss.detach())*len(ids)
    assess("kl",(.5,1.))
    held_loss,stage,step,matrix_bf,bias_fp=best
    minor=matrix_bf[:256,:256].float().cpu().numpy()
    sv=np.linalg.svd(minor,compute_uv=False)
    emit(kind="fit",arm=arm,shape=list(matrix_bf.shape),training_positions=len(x),validation_positions=len(v),
         ridge_relative_error=err,epoch_mean_kl=total/len(x),validation=stages,chosen_stage=stage,chosen_step=step,
         chosen_validation_kl=held_loss,minor_rank=int((sv>sv[0]*256*np.finfo(np.float32).eps).sum()),
         minor_extreme_singular=[float(sv[-1]),float(sv[0])])
    return dict(matrix=matrix_bf,bias=bias_fp,center=center,inverse=inverse,step=step)


def apply_readout(doc,feature,fit):
    x=((doc[feature].float()-fit["center"])*fit["inverse"]).bfloat16()
    return translate(x,doc["shallow"],fit["matrix"],fit["bias"],fit["step"])


@torch.no_grad()
def test(head,data,records,models,ref,emit):
    result=[]
    for source,doc in zip(records,data,strict=True):
        d,i=source["domain"],source["i"]
        target=doc["target"]
        q=head(doc["teacher"]).float().log_softmax(-1)
        teacher_top=q.argmax(-1)
        states={"base":doc["shallow"]}
        for arm,m in models.items():
            states[arm]=apply_readout(doc,ARMS[arm],m)
        states["shifted"]=apply_readout(doc,"shifted",models["temporal"])
        rows={}
        for arm,h in states.items():
            lp=head(h).float().log_softmax(-1)
            rows[arm+"__kl"]=(q.exp()*(q-lp)).sum(-1).cpu().numpy()
            rows[arm+"__nll"]=(-lp.gather(1,target[:,None])[:,0]).cpu().numpy()
            rows[arm+"__top"]=lp.argmax(-1).cpu().numpy().astype(np.int32)
        mask=(ref["domain"]==d)&(ref["document"]==i)
        pos=ref["position"][mask]
        err=np.abs(rows["base__kl"][pos]-ref["merged_q4_phase__kl"][mask]).max()
        if (err>.000025 or not np.array_equal(rows["base__top"][pos],ref["merged_q4_phase__top"][mask])
                or not np.array_equal(teacher_top.cpu().numpy()[pos],ref["teacher_top"][mask])):
            raise ValueError(f"unmodified final-head replay differs {d} {i} {err}")
        rows.update(domain=np.full(len(q),d),document=np.full(len(q),i),position=np.arange(len(q)),
                    target=target.cpu().numpy().astype(np.int32),teacher_top=teacher_top.cpu().numpy().astype(np.int32))
        result.append(rows)
        emit(kind="test_document",domain=d,i=i,positions=len(q),max_baseline_error=float(err),
             kl={k:float(rows[k+"__kl"].mean()) for k in states})
    return {k:np.concatenate([r[k] for r in result]) for k in result[0]}


def main(args):
    start=perf_counter()
    cap=read(args.capture)
    if (cap[-1]["kind"]!="complete" or cap[0]["hashes"].get(str(args.metrics))!=digest(args.metrics)
            or cap[0]["hashes"].get(str(args.protocol))!=digest(args.protocol)):
        raise ValueError("different source capture")
    torch.set_num_threads(6)
    model,_=load_model(args.assets/"huginn","musa")
    head=model.lm_head
    head.requires_grad_(False)
    del model
    data=load_data(cap[1:-1],args.scratch)
    test_docs=[r for r in cap[1:-1] if r["domain"] not in ("fit","validation")]
    ref=np.load(args.metrics,allow_pickle=False)
    with (args.output/"fit.jsonl").open("x",buffering=1) as f:
        def emit(**r):
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=cap[0]["revision"],wiki_revision=cap[0]["wiki_revision"],torch=str(torch.__version__),
             hashes={str(p):digest(p) for p in (args.capture,args.metrics,args.protocol,Path(__file__))})
        models={}
        weight_bytes=0
        for arm in ARMS:
            began=perf_counter()
            m=trained_arm(arm,data,head,emit)
            models[arm]=m
            path=args.scratch/f"readout-{arm}.npz"
            with path.open("xb") as out:
                np.savez(out,step=m["step"],matrix=m["matrix"].cpu().view(torch.int16).numpy().view(np.uint16),
                         bias=m["bias"].cpu().numpy(),center=m["center"].cpu().numpy(),inverse=m["inverse"].cpu().numpy())
            weight_bytes+=path.stat().st_size
            emit(kind="weights",arm=arm,sha256=digest(path),file=path.name,bytes=path.stat().st_size,
                 seconds=perf_counter()-began,sample=m["matrix"][:2,:4].float().tolist())
            print("fitted",arm,round(perf_counter()-start,1),flush=True)
            if torch.musa.max_memory_allocated()>30*2**30:
                raise MemoryError("card cap reached")
        rows=test(head,data["held"],test_docs,models,ref,emit)
        with (args.output/"positions.npz").open("xb") as out:
            np.savez_compressed(out,**rows)
        sync("musa")
        if weight_bytes+cap[-1]["features_bytes"]>.95*2**30:
            raise ValueError("scratch cap exceeded")
        emit(kind="complete",seconds=perf_counter()-start,peak_bytes=torch.musa.max_memory_allocated(),
             checkpoint_bytes=weight_bytes,rows_sha256=digest(args.output/"positions.npz"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","capture","metrics","protocol","output"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
