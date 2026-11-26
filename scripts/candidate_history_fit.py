"""Fit convex candidate-specific score corrections with an exact tail normalizer."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from logit_direction import digest, read


MODES=("current","uniform","reversed","routed")


def design(data,mode):
    lq=data["logq"]
    n,k=lq.shape
    lg=np.log1p(np.arange(k,dtype=float))[None,:]
    base=np.stack(np.broadcast_arrays(lq,lq*lq,lq-lq[:,:1],lg,data["entropy"][:,None],data["tailq"][:,None]),axis=-1)
    return base if mode=="current" else np.concatenate((base,data[mode]),axis=-1)


def objective(params,x,code,lq,target,tail,penalty):
    n,k=lq.shape
    width=x.shape[1]
    bias=params[width:]
    shift=(x@params[:width]).reshape(n,k)+np.r_[bias,0.][code]
    terms=lq+shift
    high=np.maximum(terms.max(axis=1),np.log(tail))
    prob=np.exp(terms-high[:,None])
    total=tail*np.exp(-high)+prob.sum(1)
    residual=(prob/total[:,None]-target)/n
    grad=np.r_[x.T@residual.ravel(),np.bincount(code.ravel(),weights=residual.ravel(),minlength=len(bias)+1)[:-1]]
    loss=np.mean(high+np.log(total)-(target*shift).sum(1))
    return float(loss+.5*(penalty*params)@params),grad+penalty*params


def fit(data,mode,index):
    raw=design(data,mode)
    n,k,width=raw.shape
    flat=raw.reshape(-1,width)
    center=flat.mean(0)
    scale=flat.std(0).clip(.001)
    x=np.column_stack((np.ones(len(flat)),(flat-center)/scale))
    active=index.max()
    penalty=np.r_[np.full(x.shape[1],.001),np.full(active,1/n)]
    code=index[data["ids"]]
    args=(x,code,data["logq"],data["teacher_prob"],data["tailq"],penalty)
    # The 55 heads are correlated. Condition the coordinates with the Fisher
    # matrix of the original shallow probabilities, keeping the same objective.
    q=np.exp(data["logq"])
    mean_x=np.einsum("nk,nkf->nf",q,x.reshape(n,k,-1))
    fisher=(x.T @ (q.ravel()[:,None]*x)-mean_x.T@mean_x)/n+np.diag(penalty[:x.shape[1]])
    transform=np.linalg.inv(np.linalg.cholesky(fisher).T)
    freq=np.bincount(code.ravel(),weights=(q*(1-q)).ravel(),minlength=active+1)[:-1]
    bias_scale=1/np.sqrt(freq/n+penalty[x.shape[1]:])
    def unscale(u):
        return np.r_[transform@u[:x.shape[1]],bias_scale*u[x.shape[1]:]]
    def conditioned(u):
        val,g=objective(unscale(u),*args)
        return val,np.r_[transform.T@g[:x.shape[1]],bias_scale*g[x.shape[1]:]]
    solution=minimize(conditioned,np.zeros(len(penalty)),method="L-BFGS-B",jac=True,
                      options=dict(maxiter=180,gtol=1e-7,ftol=1e-13,maxcor=12))
    params=unscale(solution.x)
    value,gradient=objective(params,*args)
    gap=float(.5*(gradient/penalty)@gradient)
    if not np.isfinite(value) or gap>.00020:
        raise ValueError(f"{mode} loss uncertified: {gap:g} after {solution.nit} steps")
    return dict(params=params,center=center,scale=scale),dict(loss=value,iterations=int(solution.nit),
                strong_convex_gap=gap,max_gradient=float(np.abs(gradient).max()),optimizer_message=str(solution.message))


def score(data,shift):
    lq=data["logq"]
    terms=lq+shift
    z=np.logaddexp(np.log(data["tailq"]),np.logaddexp.reduce(terms,axis=1))
    kl=data["native_kl"]+z-(data["teacher_prob"]*shift).sum(1)
    nll=data["native_nll"]+z-(shift*(data["label"][:,None]==data["ids"])).sum(1)
    vocab=np.column_stack((data["ids"],data["outside_id"]))
    all_scores=np.column_stack((terms,data["outside"]))
    best=np.where(all_scores==all_scores.max(1,keepdims=True),vocab,65536).min(1)
    if not np.isfinite(kl).all() or kl.min() < -1e-5:
        raise ValueError("invalid sparse output")
    return dict(kl=kl.tolist(),nll=nll.tolist(),chosen=best.tolist())


def apply(data,mode,fitted,index):
    raw=design(data,mode)
    p,center,scale=(fitted[s] for s in ("params","center","scale"))
    width=len(center)+1
    feature=((raw-center)/scale) @ p[1:width]
    return score(data,p[0]+feature+np.r_[p[width:],0.][index[data["ids"]]])


def check():
    rng=np.random.default_rng(141)
    n,k,v=9,4,12
    ids=np.stack([rng.choice(v,k,replace=False) for _ in range(n)])
    q,p=rng.dirichlet(np.ones(v),n),rng.dirichlet(np.ones(v),n)
    sel=np.arange(n)[:,None]
    lq=np.log(q[sel,ids])
    tail=1-q[sel,ids].sum(1)
    x=rng.normal(size=(n*k,5))
    code=ids%4
    params=rng.normal(size=8)
    pen=np.full(8,.02)
    args=(x,code,lq,p[sel,ids],tail,pen)
    loss,g=objective(params,*args)
    for i in range(len(g)):
        dx=np.zeros_like(params)
        dx[i]=1e-5
        numeric=(objective(params+dx,*args)[0]-objective(params-dx,*args)[0])/(2e-5)
        np.testing.assert_allclose(numeric,g[i],atol=1e-8)
    shift=(x@params[:5]).reshape(n,k)+np.r_[params[5:],0.][code]
    logits=np.log(q)
    logits[sel,ids]+=shift
    logp=logits-np.logaddexp.reduce(logits,axis=1)[:,None]
    direct=np.mean((p*(np.log(q)-logp)).sum(1))+.5*(pen*params)@params
    np.testing.assert_allclose(loss,direct,atol=1e-10)
    print("sparse full-vocabulary objective and its gradients verified")


def run(args):
    start=perf_counter()
    capture,ref=read(args.capture),read(args.reference)
    if capture[-1].get("positions")!=12800 or capture[0]["reference_sha256"]!=digest(args.reference):
        raise ValueError("incomplete or different source")
    docs=[r for r in capture if r["kind"]=="document"]
    saved={}
    for r in docs:
        path=args.scratch/r["file"]
        if digest(path)!=r["file_sha256"]:
            raise ValueError("source features differ")
        with np.load(path,allow_pickle=False) as source:
            fields={}
            for name in source.files:
                value=source[name]
                if value.dtype.kind=="f" and name not in ("routed","reversed","uniform"):
                    value=value.astype(np.float64)
                fields[name]=value
            saved[r["corpus"],r["i"]]=fields
    train=[saved["train",i] for i in range(96)]
    data={s:np.concatenate([d[s] for d in train]) for s in train[0]}
    if len(data["ids"])!=9216:
        raise ValueError("bad training population")
    active=np.flatnonzero(np.bincount(data["ids"].ravel(),minlength=65536)>=16)
    index=np.full(65536,len(active),dtype=int)
    index[active]=np.arange(len(active))
    fit_stats,weights={},{}
    for mode in MODES:
        weights[mode],fit_stats[mode]=fit(data,mode,index)
        print(f"{mode} fit after {perf_counter()-start:.1f}s",flush=True)
    package={m+"_"+k:a for m,d in weights.items() for k,a in d.items()}
    with args.weights.open("xb") as f:
        np.savez(f,active=active,**package)
    controls={(r["corpus"],r["i"],r["arm"]):r for r in ref if r["kind"]=="arm" and r["arm"].startswith("native")}
    with np.load(args.weights,allow_pickle=False) as loaded:
        packed={m:{k:loaded[m+"_"+k] for k in ("params","center","scale")} for m in MODES}
        np.testing.assert_array_equal(active,loaded["active"])
    with args.output.open("x",buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=capture[0]["revision"],wiki_revision=capture[0]["wiki_revision"],
             capture_sha256=digest(args.capture),reference_sha256=digest(args.reference),weights_sha256=digest(args.weights),
             training_positions=len(data["ids"]),active_words=len(active),fits=fit_stats,numpy=np.__version__)
        count=0
        for meta in docs:
            c,i=meta["corpus"],meta["i"]
            if c=="train":
                continue
            d=saved[c,i]
            base=score(d,np.zeros_like(d["logq"]))
            prior=controls[c,i,"native4"]
            if base["chosen"]!=prior["chosen"] or max(abs(a-b) for a,b in zip(base["kl"],prior["kl"]))>1e-5:
                raise ValueError("incorrect sparse prediction baseline")
            p=d["teacher_prob"]
            tailp=(1-p.sum(1)).clip(1e-14)
            ideal=np.log(p)-d["logq"]-np.log(tailp/d["tailq"])[:,None]
            arms={m:apply(d,m,packed[m],index) for m in MODES}
            arms["oracle"]=score(d,ideal)
            # Equal teacher logits must remain equal. Subtracting a shallow logit
            # and then adding it back can perturb an exact tie by one float64 ulp.
            oracle_scores=np.column_stack((np.log(p),d["outside"]+np.log(tailp/d["tailq"])))
            word_ids=np.column_stack((d["ids"],d["outside_id"]))
            arms["oracle"]["chosen"]=np.where(
                oracle_scores==oracle_scores.max(1,keepdims=True),word_ids,65536).min(1).tolist()
            count+=len(d["ids"])
            emit(kind="document",corpus=c,i=i,token_sha256=meta["token_sha256"],arms=arms)
        if count!=3584 or file.tell()+args.weights.stat().st_size>4*2**20:
            raise ValueError("bad size or support")
        emit(kind="complete",positions=count,seconds=perf_counter()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("capture","reference","scratch","weights","output"):
        parser.add_argument(a,type=Path,nargs="?")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.check:
        check()
    else:
        run(args)
