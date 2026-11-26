"""Bound recovery after a late-four forecast, including a second output read and calibrated online gates."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye,kron

from depth_routing_bound import hull
from logit_direction import digest,read
from matched_response_cost import optimize,qmean,quality
from source_additivity import min_cost


BASE=("native4","native5","native6","native7","native8","raw4","zero4","plain_diag","plain_rank",
      "late5","late5_diag","late5_rank","table_raw","lex_diag","lex_rank","sham_diag","sham_rank")
RECOVER=("late5_rank","native7","native8")


def baseline_curve(qualities,prices):
    choices={n:{"kl":v} for n,v in qualities.items()}
    return [(prices[n],qualities[n]) for n in hull(choices,prices)]


def envelope(losses,names,cost,reference,check):
    n=len(losses["raw4"])
    edges=[]
    origin=np.mean(losses["raw4"])
    for i in range(n):
        points={name:{"kl":losses[name][i]} for name in names}
        line=hull(points,cost)
        if line[0]!="raw4":
            raise ValueError("cheapest path changed")
        for a,b in zip(line,line[1:]):
            delta=points[a]["kl"]-points[b]["kl"]
            increase=cost[b]-cost[a]
            edges.append((delta/increase,increase/n,delta/n))
    edges.sort(reverse=True)
    cash=cost["raw4"]+np.r_[0.,np.cumsum([r[1] for r in edges])]
    kl=np.maximum(0.,origin-np.r_[0.,np.cumsum([r[2] for r in edges])])
    if np.any(np.diff(kl)>1e-12) or np.any(np.diff(cash)<=0):
        raise ValueError("invalid attainable quality frontier")
    knots=list(cash)
    for _,y in reference:
        if kl[-1]<=y<=kl[0]:
            knots.append(float(np.interp(y,kl[::-1],cash[::-1])))
    def point(c):
        y=float(np.interp(c,cash,kl))
        other=min_cost(y,reference)
        return dict(candidate_GB=float(c),kl=y,baseline_GB=other,ratio=other/c)
    best=max(map(point,knots),key=lambda p:p["ratio"])
    targets={}
    for name in ("late5_rank","native7"):
        target=float(np.mean(losses[name]))
        if target>=kl[-1]-1e-12:
            c=float(np.interp(target,kl[::-1],cash[::-1]))
            targets[name]=dict(kl=target,cheapest_GB=c,ratio=min_cost(target,reference)/c)
    if check:
        mat=np.stack([losses[name] for name in names],axis=1)
        prices=np.asarray([cost[name] for name in names])
        lp=linprog(mat.ravel()/n,A_ub=np.tile(prices,n)[None,:]/n,b_ub=[best["candidate_GB"]],
                   A_eq=kron(eye(n),np.ones((1,len(names))),format="csr"),b_eq=np.ones(n),bounds=(0,1),method="highs")
        if not lp.success or abs(float(lp.fun)-best["kl"])>1e-7:
            raise ValueError("independent per-position LP disagrees")
        best["lp_kl"]=float(lp.fun)
    return dict(best=best,targets=targets,segments=len(edges),minimum_kl=float(kl[-1]))


def run(args):
    signal,base,old=read(args.signals),read(args.reference),read(args.archive)
    prior=json.loads(args.prior.read_text())
    ledger=json.loads(args.ledger.read_text())["matrix_budget"]
    if (signal[-1].get("positions")!=2048 or signal[0]["manifest_sha256"]!=digest(args.manifest)
            or signal[0]["protocol_sha256"]!=digest(args.protocol) or base[0]["reference_sha256"]!=digest(args.archive)
            or prior["inputs_sha256"][args.reference.name]!=digest(args.reference)):
        raise ValueError("unverified evidence or missing positions")
    raw={(r["corpus"],r["i"],r["arm"]):r for r in base if r["kind"]=="arm"}
    previous={(r["corpus"],r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    docs={(r["corpus"],r["i"]):r for r in base if r["kind"]=="document"}
    sig={(r["corpus"],r["i"]):r for r in signal if r["kind"]=="scores"}
    if set(docs)!=set(sig) or len(sig)!=16:
        raise ValueError("document set differs")
    price=prior["matrix_bytes"].copy()
    core=price["native8"]-price["native7"]
    readout=ledger["coda_and_head_bytes"]
    if price["raw4"]!=ledger["prelude_bytes"]+4*core+readout:
        raise ValueError("BF16 readout price does not match the four-sweep price")
    rows={}
    policies={}
    counts={}
    logit_errors=[]
    for k,r in docs.items():
        logit_errors.append(float(np.max(np.abs(np.asarray(sig[k]["kl_original"])-raw[(*k,"raw4")]["kl"]))))
        if sig[k]["sha256"]!=r["token_sha256"] or logit_errors[-1]>2e-5:
            raise ValueError("wrong shallow logits or test ids")
        for name in BASE:
            before={"late5":"raw0","late5_diag":"diag0","late5_rank":"rank0","native5":"native5","native6":"native6"}
            rows[(*k,name)]=previous[(*k,before[name])] if name in before else raw[(*k,name)]
        for method,thresholds in signal[0]["thresholds"].items():
            for frac,threshold in zip(signal[0]["fractions"],thresholds,strict=True):
                name=f"{method}_{int(frac*100)}"
                policies[name]=method
                switch=np.asarray(sig[k]["scores"][method])>threshold
                counts[(*k,name)]=int(np.count_nonzero(switch))
                rows[(*k,name)]={f:np.where(switch,rows[(*k,"native8")][f],rows[(*k,"raw4")][f]).tolist()
                                 for f in ("kl","nll","chosen")}
    names=(*BASE,*policies)
    q={n:[] for n in names}
    domains={}
    for corpus in ("wiki_test","pg19"):
        keys=sorted(k for k in docs if k[0]==corpus)
        detail={}
        for n in names:
            per=[quality(rows,k,n,rows[(*k,"native8")]["chosen"]) for k in keys]
            triple=[qmean(col) for col in zip(*per,strict=True)]
            q[n].extend(triple)
            detail[n]=dict(kl=float(triple[0]),nll=float(triple[1]),teacher_matches=int(1024*(1-triple[2])))
        static=baseline_curve({n:detail[n]["kl"] for n in BASE},{n:price[n]/1e9 for n in BASE})
        for n in policies:
            paid=sum(counts[(*k,n)] for k in keys)/1024
            cost=price["raw4"]+paid*(4*core+readout)
            detail[n].update(fraction=paid,paid_GB=cost/1e9,kl_cost_ratio=min_cost(detail[n]["kl"],static)*1e9/cost)
        loss={n:np.concatenate([rows[(*k,n)]["kl"] for k in keys]) for n in ("raw4",*RECOVER)}
        limits={}
        for timing,fee in (("before_readout",0),("after_readout",readout)):
            # Give preparation of the calibrated late-five row and all shared extra lanes free.
            costs={n:(price["raw4"]+j*core+(fee if j else 0))/1e9 for n,j in
                   (("raw4",0),("late5_rank",1),("native7",3),("native8",4))}
            limits[timing]={}
            for rs in (("late5_rank",),("native7",),("native8",),RECOVER):
                name=rs[0] if len(rs)==1 else "any"
                limits[timing][name]=envelope(loss,("raw4",*rs),costs,static,len(rs)>1)
        domains[corpus]=dict(scores=detail,oracle=limits)
    for n in policies:
        paid=sum(counts[(*k,n)] for k in docs)
        price[n]=price["raw4"]+Fraction(paid*(4*core+readout),2048)
    simple=[n for n,method in policies.items() if method!="history"]
    compared={}
    for n in policies:
        result=optimize(q,price,BASE,n)
        compared[n]=dict(static=result["mean_GB"]*1e9/float(price[n]))
        if policies[n]=="history":
            result=optimize(q,price,(*BASE,*simple),n)
            compared[n].update(with_confidence=result["mean_GB"]*1e9/float(price[n]),certificate=result)
    return dict(revision=signal[0]["revision"],wiki_revision=signal[0]["wiki_revision"],readout_bytes=readout,
                four_bytes=price["raw4"],core_bytes=core,max_fp64_kl_difference=max(logit_errors),matched_common=compared,corpora=domains,
                inputs_sha256={k:digest(v) for k,v in vars(args).items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("signals","reference","archive","prior","ledger","manifest","protocol"):
        p.add_argument(name,type=Path)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
