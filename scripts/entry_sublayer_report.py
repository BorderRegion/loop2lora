"""Audit pair reversals, ideal pair repair, actual masks, and matched-cost routing frontiers."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron
from scipy.special import logsumexp, xlogy

from coda_margin_dynamics import DOMAINS, common_policy, metrics
from completion_frontier import baseline_curve
from depth_routing_bound import hull
from logit_direction import digest, read
from source_additivity import min_cost


def frontier(losses, costs):
    names = list(losses)
    n = len(losses[names[0]])
    cash, quality, edges = 0., 0., []
    for j in range(n):
        line = hull({k:{"kl":losses[k][j]} for k in names}, costs)
        cash += costs[line[0]] / n
        quality += losses[line[0]][j] / n
        for a, b in zip(line,line[1:]):
            spend = costs[b]-costs[a]
            gain = losses[a][j]-losses[b][j]
            edges.append((gain/spend, spend/n, gain/n))
    edges.sort(reverse=True)
    c = cash + np.r_[0., np.cumsum([e[1] for e in edges])]
    y = np.maximum(0., quality - np.r_[0., np.cumsum([e[2] for e in edges])])
    if np.any(np.diff(c) <= 0) or np.any(np.diff(y) > 1e-11):
        raise ValueError("invalid position-conditioned frontier")
    return c, y


def price_frontier(candidate, ref):
    cs, ys = candidate
    rc, ry = ref
    # On each pair of segments the ratio is a quotient of affine functions.
    levels = np.unique(np.r_[ys, ry[(ry <= ys[0]) & (ry >= ys[-1])]])
    levels = levels[levels >= ry[-1]-1e-10]
    best = None
    for y in levels:
        cash = float(np.interp(y, ys[::-1], cs[::-1]))
        compare = float(np.interp(y, ry[::-1], rc[::-1]))
        pt = dict(ratio=compare/cash, candidate_GB=cash, baseline_GB=compare, kl=float(y))
        if best is None or pt["ratio"] > best["ratio"]:
            best = pt
    if best is None:
        raise ValueError("incomparable cost frontiers")
    return best


def verify_price(opt, losses, cost):
    names = list(losses)
    a = np.stack([losses[k] for k in names], axis=1)
    n,m = a.shape
    actual = np.array([cost[k] for k in names])
    res = linprog(a.ravel(), A_ub=np.tile(actual, n)[None,:], b_ub=[n*opt["candidate_GB"]+2e-8],
                  A_eq=kron(eye(n),np.ones((1,m)),format="csr"), b_eq=np.ones(n),
                  bounds=(0,1), method="highs", options={"dual_feasibility_tolerance":1e-9})
    if not res.success or abs(res.fun/n-opt["kl"]) > 2e-7:
        raise ValueError(f"budget LP differs at {opt}: {res.message}, summed objective {res.fun}")
    w = res.x.reshape(n,m).mean(0)
    return dict(numeric_kl=float(res.fun/n), weights={k:float(s) for k,s in zip(names,w) if s>1e-8})


def pair_bound(z, indices, curve, price):
    p = z["late_teacher_mass"][indices,:,:2].astype(np.float64)
    eta = z["late_eta"][indices,0].astype(np.float64)
    logz = np.logaddexp(0,logsumexp(eta,axis=-1))
    q = np.exp(eta[:,:,:2]-logz[:,:,None])
    p = np.concatenate((p,1-p.sum(-1,keepdims=True)),axis=-1)
    q = np.concatenate((q,1-q.sum(-1,keepdims=True)),axis=-1)
    if max(-p.min(),-q.min())>1e-6:
        raise ValueError("impossible shortlist mass")
    gain = (xlogy(p,p)-xlogy(p,q)).sum(-1)
    residual = z["late_base_kl"][indices].astype(np.float64)-gain
    if residual.min() < -2e-5:
        raise ValueError("negative conditional-tail KL")
    value=float(residual.mean())
    return dict(kl=value, ratio=min_cost(value,curve)/price)


def reversals(rows):
    pairs=np.concatenate([r["pair"] for r in rows])
    b=pairs[:,1]
    keys=list(rows[0]["metrics"])
    margin={k:np.concatenate([r["metrics"][k]["margin"] for r in rows]) for k in keys}
    chosen={k:np.concatenate([r["metrics"][k]["chosen"] for r in rows]) for k in keys}
    wins={k: (v<0)|((v==0)&(b<pairs[:,0])) for k,v in margin.items()}
    if np.any(wins["initial"]) or not np.array_equal(pairs[:,0],chosen["initial"]):
        raise ValueError("base is not the declared top two")
    ladder=["initial","0",*[str((1<<i)-1) for i in range(1,9)]]
    path=np.stack([wins[k] for k in ladder])
    margins=np.stack([margin[k] for k in ladder])
    close=float(np.abs(np.diff(margins,axis=0).sum(axis=0)-(margins[-1]-margins[0])).max())
    if close > 1e-7:
        raise ValueError("terminal pair decomposition does not telescope")
    base=dict(teacher_pair=int(wins["teacher"].sum()), late5_pair=int(wins["255"].sum()), telescope=close,
              teacher_global_b=int((chosen["teacher"]==b).sum()), teacher_outside=int(
                  ((chosen["teacher"]!=pairs[:,0])&(chosen["teacher"]!=b)).sum()))
    for label,mask in (("shared_pair",wins["teacher"]&wins["255"]),
                       ("shared_global",(chosen["255"]==b)&(chosen["teacher"]==b))):
        trac=path[:,mask]
        first=trac.argmax(0)
        stable=len(path)-np.argmax(~trac[::-1],axis=0)
        details=[]
        for i in range(8):
            singleton=wins[str(1<<i)] & mask
            necessary=~wins[str(255^(1<<i))] & mask
            details.append(dict(single=int(singleton.sum()),single_beyond_adapter=int((singleton&~wins["0"]).sum()),
                                removed_reverses=int(necessary.sum()), both=int((singleton&necessary).sum()),
                                mean_ordered_margin_delta=float(np.diff(margins,axis=0)[i+1,mask].mean())))
        base[label]=dict(n=int(mask.sum()),first=np.bincount(first,minlength=len(path)).tolist(),
                         last=np.bincount(stable,minlength=len(path)).tolist(),
                         unstable_after_first=int((first!=stable).sum()), sublayers=details)
    return base


def run(args):
    raw,ref=read(args.raw),read(args.reference)
    old=json.loads(args.costs.read_text())
    panel=[r for r in ref if r["kind"]=="document"]
    hist=raw[0]
    docs=[r for r in raw if r["kind"]=="document"]
    if (raw[-1]["kind"]!="complete" or hist["reference_sha256"]!=digest(args.reference)
            or hist["observations_sha256"]!=digest(args.observations) or hist["script_sha256"]!=digest(args.capture)
            or hist["protocol_sha256"]!=digest(args.protocol) or old["hashes"]["raw"]!=digest(args.reference)
            or [r["index"] for r in docs]!=list(range(32))
            or any(r["token_sha256"]!=p["token_sha256"] for r,p in zip(docs,panel,strict=True))):
        raise ValueError("inputs differ")
    ordinary=[f"{fam}{j}" for fam in ("native","late") for j in range(4,9)]+["cal5"]
    old_names=ordinary+["native_odds","late_odds"]
    prices={k:old["prices"][k] for k in old_names}
    actions=["initial","prelude",*map(str,hist["masks"])]
    for k in actions:
        add=0
        if k.isdecimal():
            add=hist["adapter_bytes"]+sum(v for i,v in enumerate(hist["sublayer_bytes"]) if int(k)&(1<<i))
        prices[k]=prices["late4"]+add
    if prices["255"]!=prices["late5"]:
        raise ValueError("full pass cost did not close")
    gb={k:v/1e9 for k,v in prices.items()}
    stats,econ,geo,ceil,oracle={},{},{},{},{}
    z=np.load(args.observations,allow_pickle=False)
    for domain in ("train",*DOMAINS):
        rows=[r for r in docs if r["corpus"]==domain]
        ids=[r["index"] for r in rows]
        truth=np.concatenate([r["metrics"]["teacher"]["chosen"] for r in rows])
        def collect(objects,name,field):
            return {k:np.concatenate([r[field][name][k] for r in objects]) for k in ("kl","nll","chosen")}
        original={n:collect([panel[i] for i in ids],n,"native") for n in ordinary}
        if domain!="train":
            for name in old_names[len(ordinary):]:
                original[name]={k:np.array(v) for k,v in old["positions"][domain+"_"+name].items()}
        allarms={n:collect(rows,n,"metrics") for n in actions}
        stats[domain]={n:metrics(v,truth) for n,v in (original|allarms).items()}
        curve=baseline_curve({n:stats[domain][n]["kl"] for n in original},gb)
        econ[domain]={n:min_cost(stats[domain][n]["kl"],curve)/gb[n] for n in actions}
        ceil[domain]=pair_bound(z,ids,curve,gb["initial"])
        geo[domain]=reversals(rows)
        if domain=="train":
            continue
        ol={n:v["kl"] for n,v in original.items()}
        al={n:v["kl"] for n,v in allarms.items()}
        fr=frontier(al,gb)
        common=np.array(curve).T
        conditioned=frontier(ol,gb)
        both=frontier(ol|al,gb)
        alone=price_frontier(fr,common)
        incremental=price_frontier(both,conditioned)
        # KL=0 is exactly certified for native eight, up to rounding in the sparse LP.
        oracle[domain]=dict(actions_vs_static=alone,check_actions=verify_price(alone,al,gb),
                            all_vs_ordinary_oracle=incremental,check_increment=verify_price(incremental,ol|al,gb),
                            check_reference=verify_price(dict(candidate_GB=incremental["baseline_GB"],
                                                              kl=incremental["kl"]),ol,gb))
    z.close()
    fixed=max(actions,key=lambda n:econ["train"][n])
    matched={n:common_policy(stats,prices,old_names,n) for n in actions}
    return dict(revision=hist["revision"],wiki_revision=hist["wiki_revision"],
                hashes={n:digest(getattr(args,n)) for n in ("raw","reference","observations","costs","capture","protocol")},
                seconds=raw[-1]["seconds"], prices=prices,domains=stats,equal_kl_ratio=econ,
                trained_fixed=fixed,common_six_metrics=matched,ideal_pair_only=ceil,
                causal_reversals=geo,oracle=oracle)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("raw","reference","observations","costs","protocol","capture"):
        p.add_argument(field,type=Path)
    print(json.dumps(run(p.parse_args()),separators=(",",":"),allow_nan=False))
