"""Bound all monotone corrections to a measured vocabulary direction and fit a transferable table."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import isotonic_regression, minimize
from scipy.special import logsumexp

from logit_direction import digest, read
from quantized_membership_report import SOURCES, raw_metrics, summarize, vocab_rows
from source_additivity import min_cost
from sparse_score_bound import from_bits, logprob


EDGES=np.array([-4,-3,-2,-1.5,-1,-.5,-.25,0,.25,.5,1,1.5,2,3,4])


def pool(p,q):
    # Weighted PAV on the empirical ratios has the same pooled block MLE as KL.
    sol=isotonic_regression(q/p,weights=p)
    lifted=sol.x
    grad=np.cumsum(p*lifted-q)
    ends=sol.blocks[1:]-1
    err=max(float(np.max(grad)),float(np.max(np.abs(grad[ends]))),
            float(np.max(np.maximum(0,-np.diff(lifted)),initial=0)))
    log_tilt=np.log(lifted)
    return log_tilt,float(q@log_tilt),len(ends),err


def either(p,q):
    up,down=pool(p,q),pool(p[::-1],q[::-1])
    best=up if up[1]>=down[1] else (down[0][::-1],*down[1:])
    return best[0],best[1],best[2],max(up[3],down[3])


def toy_checks():
    rng=np.random.default_rng(18400)
    error=0.
    count=0
    for n in range(2,9):
        for _ in range(8):
            p,q=rng.random((2,n))+.01
            p/=p.sum()
            q/=q.sum()
            optimum=0.
            for bits in range(1<<(n-1)):
                split=[0]+[i+1 for i in range(n-1) if bits>>i&1]+[n]
                ps=np.add.reduceat(p,split[:-1])
                qs=np.add.reduceat(q,split[:-1])
                rates=qs/ps
                if np.all(np.diff(rates)>=0):
                    optimum=max(optimum,float(qs@np.log(rates)))
            _,gain,_,err=pool(p,q)
            error=max(error,abs(gain-optimum),err)
            count+=1
    if error>2e-12:
        raise ValueError("ordered projection failed exhaustive enumeration")
    return dict(tables=count,max_error=error)


def fit(P,Q,kind):
    orientation=-1 if kind=="down" else 1
    positive=P>0
    lp=np.full(P.shape,-np.inf)
    lp[positive]=np.log(P[positive])
    def objective(theta):
        logits=np.r_[0,theta] if kind=="free" else np.r_[0,orientation*np.cumsum(theta)]
        z=logsumexp(lp+logits,axis=1)
        gradient=(np.exp(lp+logits-z[:,None])-Q).mean(0)[1:]
        grad=gradient if kind=="free" else orientation*np.cumsum(gradient[::-1])[::-1]
        return float(np.mean(z-Q@logits)),grad
    bounds=[(-16,16) if kind=="free" else (0,8)]*len(EDGES)
    sol=minimize(objective,np.zeros(len(EDGES)),method="L-BFGS-B",jac=True,bounds=bounds,
                 options=dict(ftol=1e-13,gtol=1e-8,maxiter=500,maxcor=25))
    if not sol.success:
        raise ValueError(f"calibration optimizer failed: {sol.message}")
    table=np.r_[0,sol.x] if kind=="free" else np.r_[0,orientation*np.cumsum(sol.x)]
    return dict(table=table.tolist(),loss=float(sol.fun),iterations=int(sol.nit),kind=kind)


def main(args):
    start=perf_counter()
    toy=toy_checks()
    cap=read(args.capture)
    old=json.loads(args.reference.read_text())
    base=np.load(args.metrics,allow_pickle=False)
    if (old["hashes"].get(str(args.capture))!=digest(args.capture)
            or old["hashes"].get(str(args.metrics))!=digest(args.metrics)):
        raise ValueError("E183 sources differ")
    docs=cap[1:-1]
    domains=base["domain"]
    raw={k:[] for k in SOURCES}
    hist={k:[] for k in SOURCES}
    rng=np.random.default_rng(18401)
    max_kkt=0.
    max_kl=0.
    max_norm=0.
    for j,(key,r4,r8,inp,t) in enumerate(vocab_rows(docs,args.scratch,args.teachers)):
        if key!=(domains[j],base["document"][j],base["position"][j]):
            raise ValueError("wrong input order")
        lp,lq=logprob(r4),logprob(r8)
        p,q=np.exp(lp),np.exp(lq)
        basekl=float(q@(lq-lp))
        perm=rng.permutation(len(p))
        for n in SOURCES:
            rs=from_bits(inp[n][t])
            v,ids=np.unique(rs-r4,return_inverse=True)
            P,Q=np.bincount(ids,weights=p),np.bincount(ids,weights=q)
            tilt,info,blocks,err=either(P,Q)
            proposed=lp+tilt[ids]
            z=logsumexp(proposed)
            actual=raw_metrics(proposed-z,lq,q,base["target"][j])
            max_kl=max(max_kl,abs(actual["kl"]-basekl+info))
            max_norm=max(max_norm,abs(z))
            max_kkt=max(max_kkt,err)
            rand_ids=ids[perm]
            RP,RQ=np.bincount(rand_ids,weights=p),np.bincount(rand_ids,weights=q)
            _,random_info,random_blocks,err=either(RP,RQ)
            max_kkt=max(max_kkt,err)
            raw[n].append(dict(**actual,bins=len(v),blocks=blocks,random_blocks=random_blocks,
                     random_kl=basekl-random_info,free_kl=basekl-float(Q@np.log(Q/P)),
                     random_free_kl=basekl-float(RQ@np.log(RQ/RP))))
            maximum=rs.max()
            normalized=v+(r4[0]-lp[0])-(maximum+np.log(np.exp(rs-maximum).sum()))
            b=np.searchsorted(EDGES,normalized,side="right")
            hist[n].append((np.bincount(b,weights=P,minlength=len(EDGES)+1),
                            np.bincount(b,weights=Q,minlength=len(EDGES)+1)))
        if j+1 in (384,896):
            print("ordered vocabulary projections",j+1,round(perf_counter()-start,1),file=sys.stderr,flush=True)
    if max(max_kkt,max_kl,max_norm)>1e-8:
        raise ValueError(f"incorrect monotone projection: {max_kkt} {max_kl} {max_norm}")
    learned={}
    for d,other in (("wiki_test","pg19"),("pg19","wiki_test")):
        train=domains==other
        learned[d]={}
        for n in SOURCES:
            P,Q=np.array(hist[n]).transpose(1,0,2)
            mono=min([fit(P[train],Q[train],k) for k in ("up","down")],key=lambda x:x["loss"])
            learned[d][n]=dict(monotone=mono,free=fit(P[train],Q[train],"free"))
    fitted={}
    for j,(key,r4,r8,inp,t) in enumerate(vocab_rows(docs,args.scratch,args.teachers)):
        lp,lq=logprob(r4),logprob(r8)
        q=np.exp(lq)
        for n in SOURCES:
            ls=logprob(from_bits(inp[n][t]))
            bins=np.searchsorted(EDGES,ls-lp,side="right")
            for mode,cal in learned[key[0]][n].items():
                tilted=logprob(lp+np.array(cal["table"])[bins])
                fitted.setdefault(n+"_"+mode,[]).append(raw_metrics(tilted,lq,q,base["target"][j]))
    output={k:base[k] for k in ("domain","document","position","teacher_top")}
    for n,records in raw.items():
        for k in records[0]:
            output[n+"_oracle__"+k]=np.array([r[k] for r in records])
    for n,records in fitted.items():
        for k in records[0]:
            output[n+"__"+k]=np.array([r[k] for r in records])
    with args.rows.open("xb") as f:
        np.savez_compressed(f,**output)
    report={}
    for d in learned:
        mask=domains==d
        reference=old["domains"][d]["metrics"]
        paid=old["prices"]
        arms=[a for a in reference if ("oracle" not in a and not a.startswith("ideal")
               and (a in old["prices"]))]
        fixed=sorted((paid[a],reference[a]["kl"]) for a in arms)
        measured=summarize(output,d,base["teacher_top"])
        curves={}
        for n in SOURCES:
            cost=paid[n+"_binary"]
            for mode in ("oracle","monotone","free"):
                a=n+"_"+mode
                measured[a]["same_kl_ratio"]=min_cost(measured[a]["kl"],fixed)/cost
                measured[a]["extra_bytes_for_1_15"]=min_cost(measured[a]["kl"],fixed)/1.15-cost
            curves[n]={k:float(output[n+"_oracle__"+k][mask].mean()) for k in
                       ("bins","blocks","random_blocks","free_kl","random_kl","random_free_kl")}
            curves[n]["unrestricted_ratio"]=min_cost(curves[n]["free_kl"],fixed)/cost
        report[d]=dict(metrics=measured,curves=curves)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak>2**30 or args.rows.stat().st_size>2*2**20:
        raise MemoryError("registered cap exceeded")
    print(json.dumps(dict(revision=old["revision"],domains=report,fits=learned,edges=EDGES.tolist(),
          seconds=perf_counter()-start,peak_bytes=peak,small=toy,max_normalization_error=max_norm,
          max_kkt_error=max_kkt,max_kl_error=max_kl,hashes={str(p):digest(p) for p in (args.capture,args.reference,
               args.metrics,args.protocol,Path(__file__),args.rows)}),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","metrics","reference","scratch","teachers","protocol","rows"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
