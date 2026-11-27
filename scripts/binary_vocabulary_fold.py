"""Bound the full-vocabulary improvement from one context-dependent binary logit tilt."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar

from logit_direction import digest, read
from source_additivity import min_cost
from sparse_score_bound import from_bits, logprob


def best_cut(score, p, q):
    # Whole ties form a single observable class. Both masses of small tails are
    # accumulated from the corresponding edge to avoid loss in subtraction.
    values, groups = np.unique(score, return_inverse=True)
    if len(values)==1:
        return np.zeros(len(p),dtype=bool),float(values[0]),0.
    pbin = np.bincount(groups,weights=p)
    qbin = np.bincount(groups,weights=q)
    low_p,low_q = pbin.cumsum()[:-1],qbin.cumsum()[:-1]
    high_p,high_q = pbin[::-1].cumsum()[-2::-1],qbin[::-1].cumsum()[-2::-1]
    recovered = low_q*np.log(low_q/low_p)+high_q*np.log(high_q/high_p)
    at = int(recovered.argmax())
    return score<=values[at],float(values[at]),float(recovered[at])


def group_stats(mask, lp, p, q, target):
    full = lp.argmax()
    if not mask.any():
        return dict(log_in=-1e20,log_out=0.,q_in=0.,oracle_delta=0.,
                    best_in=-1e20,id_in=0,best_out=float(lp[full]),id_out=int(full),
                    in_group=False,count=0)
    pi,po = p[mask].sum(),p[~mask].sum()
    qi,qo = q[mask].sum(),q[~mask].sum()
    ins = np.flatnonzero(mask)
    outs = np.flatnonzero(~mask)
    a,b = ins[lp[ins].argmax()],outs[lp[outs].argmax()]
    return dict(log_in=float(np.log(pi)),log_out=float(np.log(po)),q_in=float(qi),
                oracle_delta=float(np.log(qi/qo)-np.log(pi/po)),best_in=float(lp[a]),id_in=int(a),
                best_out=float(lp[b]),id_out=int(b),in_group=bool(mask[target]),count=int(mask.sum()))


def output(base, stats, delta):
    shift = float(np.logaddexp(stats["log_in"]+delta,stats["log_out"]))
    a,b = stats["best_in"]+delta,stats["best_out"]
    top = min(stats["id_in"],stats["id_out"]) if a==b else (stats["id_in"] if a>b else stats["id_out"])
    return dict(kl=base["kl"]+shift-delta*stats["q_in"],
                nll=base["nll"]+shift-delta*stats["in_group"],top=top)


def exhaustive():
    rng = np.random.default_rng(18100)
    cases, largest = 0,0.
    for n in range(2,10):
        for _ in range(7):
            logits = rng.integers(-8,9,(2,n))*.25
            lp,lq = (logprob(v) for v in logits)
            p,q = np.exp(lp),np.exp(lq)
            mask,_,best = best_cut(logits[1]-logits[0],p,q)
            possible = np.arange(1,2**n-1)[:,None] >> np.arange(n) & 1
            mass = lambda prob: np.sum(possible*prob,axis=1)
            pi,qi = mass(p),mass(q)
            po,qo = (1-possible)@p,(1-possible)@q
            all_gains = qi*np.log(qi/pi)+qo*np.log(qo/po)
            base = dict(kl=float(q@(lq-lp)),nll=float(-lp[0]))
            st = group_stats(mask,lp,p,q,0)
            direct = logprob(lp+st["oracle_delta"]*mask)
            row = output(base,st,st["oracle_delta"])
            largest = max(largest,abs(all_gains.max()-best),abs(row["kl"]-float(q@(lq-direct))),
                          abs(row["nll"]+direct[0]),abs(base["kl"]-best-row["kl"]))
            cases += 1
    if largest>1e-10:
        raise ValueError("likelihood-ratio partition failed enumeration")
    return dict(cases=cases,max_error=float(largest))


def analyze(raw, target, seed):
    r3,r4,r8 = raw
    l3,l4,l8 = (logprob(v) for v in raw)
    p3,p,q = np.exp(l3),np.exp(l4),np.exp(l8)
    base = dict(kl=float(q@(l8-l4)),nll=float(-l4[target]),top=int(l4.argmax()))
    change = r4-r3
    orderings = {"likelihood":r8-r4, "shallow":r4, "drift":change,
                 "permuted":np.random.default_rng(seed).permutation(change)}
    methods = {}
    max_audit = 0.
    for name,order in orderings.items():
        mask,cut,gain = best_cut(order,p,q)
        stats = group_stats(mask,l4,p,q,target)
        row = output(base,stats,stats["oracle_delta"])
        direct = logprob(l4+stats["oracle_delta"]*mask)
        max_audit = max(max_audit,abs(row["kl"]-(base["kl"]-gain)),
                        abs(row["kl"]-float(q@(l8-direct))),abs(row["nll"]+direct[target]))
        if row["top"]!=int(direct.argmax()):
            raise ValueError("group maximum differs from full vocabulary argmax")
        methods[name] = dict(**row,cut=cut,count=stats["count"],delta=stats["oracle_delta"],
                             p_in=float(p[mask].sum()),q_in=stats["q_in"])
    mask,cut,_ = best_cut(change,p3,p)
    old = group_stats(mask,l3,p3,p,target)
    current = group_stats(mask,l4,p,q,target)
    delta = old["oracle_delta"]
    methods["past_mask_oracle"] = output(base,current,current["oracle_delta"])
    methods["past_unscaled"] = output(base,current,delta)
    return base,methods,dict(current=current,past_delta=delta,cut=cut),max_audit


def fit_scale(rows):
    stats = [r["past"]["current"] for r in rows]
    u = np.array([r["past"]["past_delta"] for r in rows])
    pi,po,qi = (np.array([s[k] for s in stats]) for k in ("log_in","log_out","q_in"))
    def objective(scale):
        d = scale*u
        return float(np.mean(np.logaddexp(pi+d,po)-d*qi))
    solved = minimize_scalar(objective,bounds=(-8,8),method="bounded",options={"xatol":1e-9})
    if not solved.success:
        raise ValueError("cross-domain scalar calibration failed")
    return float(min((-8.,solved.x,0.,8.),key=objective))


def main(args):
    started = perf_counter()
    toy = exhaustive()
    capture,controls = read(args.capture),np.load(args.controls,allow_pickle=False)
    geometry = json.loads(args.prices.read_text())
    references = json.loads(args.apply_cost.read_text())["matrix_budget"]
    extra = references["coda_and_head_bytes"]
    if (capture[-1]["positions"]!=896 or geometry["model_revision"]!=capture[0]["revision"]
            or geometry["hashes"].get(str(args.controls))!=digest(args.controls)):
        raise ValueError("control rows or revisions differ")
    lookup = {(str(d),int(i),int(t)):j for j,(d,i,t) in enumerate(zip(
        controls["domain"],controls["document"],controls["position"],strict=True))}
    rows = []
    for rec in capture[1:-1]:
        path = args.scratch/rec["file"]
        if digest(path)!=rec["file_sha256"]:
            raise ValueError("full-vocabulary snapshot changed")
        with np.load(path,allow_pickle=False) as archive:
            bits = archive["bits"]
        if bits.shape!=(len(rec["positions"]),3,65536):
            raise ValueError("unexpected snapshot shape")
        for t,v in zip(rec["positions"],bits,strict=True):
            d,i = rec["corpus"],rec["i"]
            j = lookup[d,i,t]
            target = int(controls["target"][j])
            base,methods,past,err = analyze(from_bits(v),target,181000+len(rows))
            if (abs(base["kl"]-controls["native4__kl"][j])>1.5e-5 or
                    base["top"]!=controls["native4__top"][j] or
                    int(from_bits(v[-1]).argmax())!=controls["native8__top"][j] or err>1e-8):
                raise ValueError("raw or analytic audit failed")
            rows.append(dict(domain=d,document=i,position=t,control_row=j,target=target,
                             base=base,values=methods,past=past,direct_error=err))
    names = ("wiki_test","pg19")
    by_domain = {d:[r for r in rows if r["domain"]==d] for d in names}
    report = {}
    for d,other in (names,names[::-1]):
        subset = by_domain[d]
        scale = fit_scale(by_domain[other])
        for r in subset:
            st = r["past"]
            r["values"]["past_calibrated"] = output(r["base"],st["current"],st["past_delta"]*scale)
        indices = np.array([r["control_row"] for r in subset])
        base_prices = geometry["prices"]
        prefix_cost = base_prices["native4"]
        fixed = sorted((price,float(controls[a+"__kl"][indices].mean(dtype=np.float64))) for a,price in base_prices.items())
        scores = {}
        for arm in subset[0]["values"]:
            outputs = [r["values"][arm] for r in subset]
            kl = float(np.mean([u["kl"] for u in outputs]))
            equivalent = min_cost(kl,fixed)
            paid = prefix_cost + (0 if arm in ("likelihood","shallow") else extra)
            choices = np.array([u["top"] for u in outputs])
            scores[arm] = dict(kl=kl,nll=float(np.mean([u["nll"] for u in outputs])),
                               matches=int(np.sum(choices==controls["native8__top"][indices])),
                               cost=paid,free_information_ratio=equivalent/prefix_cost,charged_ratio=equivalent/paid)
        report[d] = dict(positions=len(subset),scale_from_other=scale,scores=scores,
                         controls={a:float(controls[a+"__kl"][indices].mean(dtype=np.float64)) for a in base_prices})
    with args.rows.open("x") as handle:
        for r in rows:
            handle.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if len(rows)!=896 or peak>2**30 or args.rows.stat().st_size>4*2**20:
        raise ValueError("registered evidence or memory cap exceeded")
    print(json.dumps(dict(revision=capture[0]["revision"],wiki_revision=capture[0]["wiki_revision"],toy=toy,
                          peak_bytes=peak,seconds=perf_counter()-started,max_direct_error=max(r["direct_error"] for r in rows),
                          hashes={str(p):digest(p) for p in (args.capture,args.controls,args.prices,args.apply_cost,
                                                             args.protocol,args.rows,Path(__file__))},domains=report),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","scratch","controls","prices","apply_cost","protocol","rows"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
