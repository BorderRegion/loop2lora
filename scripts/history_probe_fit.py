"""Compute primal and tangent lower bounds for each budgeted affine logit readout."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from core_depth_report import read


BOX=8.
FAMILIES={"state":(0,),"history":(1,2),"joint":(0,1,2)}


class Target:
    def __init__(self,teacher,logits,label):
        logp=teacher.astype(np.float64)
        logp-=logsumexp(logp)
        p=np.exp(logp)
        raw=logits.astype(np.float64)
        self.base=raw[1]-p@raw[1]
        x=np.stack((raw[1]-raw[0],raw[2]-raw[1],raw[3]-raw[1]),axis=1)
        self.x=np.ascontiguousarray(x-(p@x))
        self.negentropy=p@logp
        self.label=label

    def objective(self,coef,columns):
        # Centering features and base by their teacher means makes the KL gradient E_q[x].
        x=self.x if columns==(0,1,2) else self.x[:,columns]
        logits=self.base+x@coef
        logz=logsumexp(logits)
        return logz+self.negentropy,np.exp(logits-logz)@x

    def score(self,coef,columns):
        logits=self.base+self.x[:,columns]@coef
        logz=logsumexp(logits)
        return dict(kl=float(logz+self.negentropy),nll=float(logz-logits[self.label]),top=int(logits.argmax()))


def solve(targets,columns):
    def evaluate(coef):
        values=[r.objective(coef,columns) for r in targets]
        return np.mean([a for a,_ in values]),np.mean([b for _,b in values],axis=0)
    ans=minimize(evaluate,np.zeros(len(columns)),jac=True,method="L-BFGS-B",
                 bounds=[(-BOX,BOX)]*len(columns),options=dict(ftol=1e-15,gtol=1e-10,maxiter=150,maxls=40))
    value,grad=evaluate(ans.x)
    # Convexity gives a lower bound over the entire registered box, even at a constrained optimum.
    lower=max(0.,float(value-grad@ans.x-BOX*np.abs(grad).sum()))
    if not np.isfinite(value) or value<lower-1e-9 or value-lower>1e-4:
        raise ValueError(f"unresolved global optimality gap: {value} vs {lower}")
    return ans.x,dict(kl=float(value),lower_kl=lower,gap=float(max(0.,value-lower)),
                      coefficients=ans.x.tolist())


def synthetic():
    rng=np.random.default_rng(6049)
    logits=rng.normal(size=(4,100))
    cols=(0,1,2)
    x=np.stack((logits[1]-logits[0],logits[2]-logits[1],logits[3]-logits[1]),axis=1)
    for expected in (np.array([-.2,.4,.7]),np.array([11.,-.2,.4])):
        teacher=logits[1]+x@expected
        target=Target(teacher,logits,2)
        fitted,proof=solve([target],cols)
        if expected[0]<BOX:
            if proof["kl"]>1e-10 or np.max(np.abs(fitted-expected))>2e-5:
                raise ValueError("interior synthetic projection failed")
        elif abs(fitted[0]-BOX)>.00001 or proof["gap"]>.00001:
            raise ValueError("boundary certificate failed")
    return True


def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    raw=read(args.capture)
    checks=synthetic()
    databases={}
    decision={}
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=raw[0]["revision"],families=FAMILIES,box=BOX,synthetic_checks=checks)
        for doc in (r for r in raw if r["kind"]=="document_complete"):
            i=doc["i"]
            path=args.arrays/doc["array_file"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=doc["array_sha256"]:
                raise ValueError("changed logit capture")
            rows=[r for r in raw if r["kind"]=="token" and r["i"]==i]
            with np.load(path) as data:
                labels=data["labels"]
                if labels.tolist()!=[r["label"] for r in rows] or len(labels)!=63:
                    raise ValueError("changed labels")
                bits=data["logits"].view(np.uint16).astype(np.uint32)
                logits=(bits<<16).view(np.float32)
                teacher=data["teacher"]
                targets=[Target(t,y,int(label)) for t,y,label in zip(teacher,logits,labels,strict=True)]
            databases[i]=targets
            metrics={k:[] for k in FAMILIES}
            for j,(target,previous) in enumerate(zip(targets,rows,strict=True)):
                zero=target.score(np.zeros(3),FAMILIES["joint"])
                old=previous["arms"]["second"]
                lp=torch.from_numpy(logits[j,1]).log_softmax(-1)
                t=torch.from_numpy(teacher[j])
                original=(t.exp()*(t-lp)).sum().item()
                base=logits[j,1].astype(np.float64)
                true=teacher[j].astype(np.float64)
                true-=logsumexp(true)
                direct=np.exp(true)@(true-base+logsumexp(base))
                if (abs(original-old["kl"])>1e-6 or abs(lp[int(labels[j])].item()+old["nll"])>1e-6
                        or int(lp.argmax())!=old["top"] or abs(zero["kl"]-direct)>1e-9):
                    raise ValueError("changed two-pass distribution")
                fits={}
                for name,cols in FAMILIES.items():
                    coef,proof=solve([target],cols)
                    actual=target.score(coef,cols)
                    if abs(actual["kl"]-proof["kl"])>1e-9:
                        raise ValueError("scored different objective")
                    fits[name]=dict(**proof,top=actual["top"],nll=actual["nll"])
                    metrics[name].append(proof["kl"])
                write(kind="token",i=i,j=j,fits=fits,fp64_minus_fp32_control=zero["kl"]-old["kl"])
            means={k:float(np.mean(values)) for k,values in metrics.items()}
            decision[i]=means["joint"]<=.02 and means["joint"]<=.8*means["state"]
            write(kind="document_complete",i=i,mean_kl=means)
            print("fitted",i,means,flush=True)
        test_fixed=len(decision)==2 and all(decision.values())
        write(kind="gate",test_cross_book=test_fixed)
        if test_fixed:
            for i,targets in databases.items():
                coef,proof=solve(databases[1-i],FAMILIES["joint"])
                scores=[t.score(coef,FAMILIES["joint"]) for t in targets]
                write(kind="cross_book",i=i,fit_book=1-i,training=proof,scores=scores)
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","arrays","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    main(a)
