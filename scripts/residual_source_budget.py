"""Certify minimum extra bytes to supply measured source outputs at the registered quality."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron

from logit_direction import digest
from stable_depth_decisions import DOMAINS, align, keys


def definition(root):
    files = [root/"203"/"positions.npz",root/"202"/"positions.npz",root/"192"/"positions.npz",root/"203"/"preflight.json"]
    r,old,panel = [dict(np.load(p,allow_pickle=False)) for p in files[:3]]
    pre = json.loads(files[3].read_text())
    fee = pre["ledger"]
    core = fee["six"]-fee["five"]
    attention = 3*fee["attention_per_loop"]
    ffn = 3*(core-2*fee["matrix"]-fee["attention_per_loop"])
    single = dict(native5=0,true0_8=0,trueN_8=0,trueA_8=attention,trueAN_8=attention,trueF_8=ffn,trueFN_8=ffn)
    menus = dict(single=single,both=dict(**single,trueAF_8=attention+ffn,trueAFN_8=attention+ffn),
                 native={f"native{i}":core*(i-5) for i in (5,6,7,8)})
    inputs = {}
    for d in DOMAINS:
        want = [k for k in keys(panel) if k[0]==d]
        targets = pre["domains"][d]["two_matrix_cost"]
        n = len(want)
        # Use integer miss counts and the registered floating thresholds as exact binary rationals.
        limit = [Fraction.from_float(targets["maximum_kl"])*n,Fraction.from_float(targets["same_cost_best_kl"]["nll"])*n,
                 Fraction(n-targets["minimum_matches"])]
        inputs[d] = {}
        for kind,options in menus.items():
            source = old if kind=="native" else r
            ix = align(source,want)
            loss = np.stack([np.stack([source[a+"__kl"][ix],source[a+"__nll"][ix],
                                       source[a+"__top"][ix]!=source["teacher"][ix]],axis=-1) for a in options],axis=1)
            inputs[d][kind] = (loss.astype(np.float64),limit,list(options.values()),list(options))
    return inputs,fee,files


def rational_bounds(loss,limit,costs,multipliers,choices):
    n,arms,_ = loss.shape
    lam = [Fraction.from_float(float(v))*10**9 for v in multipliers]
    if min(lam)<0 or len(choices)!=n or min(choices)<0 or max(choices)>=arms:
        raise ValueError("Invalid price certificate")
    selected = [Fraction(0)]*3
    lower = -sum(a*b for a,b in zip(lam,limit,strict=True))
    upper = 0
    for i,at in enumerate(choices):
        options = []
        for j,v in enumerate(loss[i]):
            row = [Fraction.from_float(float(x)) for x in v]
            options.append(costs[j]+sum(a*b for a,b in zip(lam,row,strict=True)))
            if j==at:
                selected = [a+b for a,b in zip(selected,row,strict=True)]
                upper += costs[j]
        lower += min(options)
    if any(x>y for x,y in zip(selected,limit,strict=True)) or upper<lower:
        raise ValueError("Infeasible integer witness or invalid dual")
    return lower/n,Fraction(upper,n),[float(v/n) for v in selected]


def fit_one(loss,limit,costs):
    n,k,_ = loss.shape
    bounds = np.array([float(a) for a in limit])
    objective = np.tile(np.asarray(costs)/1e9,n)
    sol = linprog(objective,A_ub=loss.transpose(2,0,1).reshape(3,-1),b_ub=bounds,
                  A_eq=kron(eye(n),np.ones(k),format="csr"),b_eq=np.ones(n),bounds=(0,None),method="highs")
    if not sol.success:
        raise ValueError(sol.message)
    shares = sol.x.reshape(n,k)
    best = shares.argmax(1)
    fractional = np.flatnonzero(shares.max(1)<1-1e-8)
    if len(fractional)>3:
        raise ValueError("Not a basic solution to three quality constraints")
    at = np.arange(n)
    min_cost,choice = None,None
    for assignments in product(range(k),repeat=len(fractional)):
        trial = best.copy()
        trial[fractional] = assignments
        if np.all(loss[at,trial].sum(0)<=bounds):
            cost = int(np.asarray(costs,dtype=np.int64)[trial].sum())
            if min_cost is None or cost<min_cost:
                min_cost,choice = cost,trial.tolist()
    if choice is None:
        raise ValueError("No integral certificate from the basic solution")
    return dict(multipliers=np.maximum(0.,-sol.ineqlin.marginals).tolist(),choice=choice)


def main(args):
    inputs,fee,files = definition(args.root)
    if args.mode=="fit":
        certificate = {d:{k:fit_one(loss,limit,costs) for k,(loss,limit,costs,_) in v.items()} for d,v in inputs.items()}
        payload = dict(certificates=certificate,hashes={str(p):digest(p) for p in files})
        with args.certificate.open("x") as f:
            print(json.dumps(payload,separators=(",",":"),allow_nan=False),file=f)
    cert = json.loads(args.certificate.read_text())
    if cert["hashes"]!={str(p):digest(p) for p in files}:
        raise ValueError("Different empirical actions or price targets")
    report = {}
    for d,menus in inputs.items():
        out = {}
        for k,(loss,limit,costs,labels) in menus.items():
            v = cert["certificates"][d][k]
            lo,up,met = rational_bounds(loss,limit,costs,v["multipliers"],v["choice"])
            counts = np.bincount(v["choice"],minlength=len(labels)).tolist()
            out[k] = dict(extra_bytes_lower=float(lo),extra_bytes_upper=float(up),lower_num=str(lo.numerator),
                          lower_den=str(lo.denominator),upper_num=str(up.numerator),upper_den=str(up.denominator),
                          counts=dict(zip(labels,counts,strict=True)),kl=met[0],nll=met[1],teacher_hits=len(loss)-round(met[2]*len(loss)))
        base = fee["five"]
        out["maximum_native_to_joint_total_ratio"] = (base+out["native"]["extra_bytes_upper"])/(base+out["both"]["extra_bytes_lower"])
        out["minimum_joint_acquisition_compression_at_fold_cost"] = out["both"]["extra_bytes_lower"]/(fee["two_matrix_cost"]-base)
        report[d] = out
    print(json.dumps(dict(domains=report,certificate_sha=digest(args.certificate),source_sha=digest(Path(__file__))),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","verify"))
    p.add_argument("root",type=Path)
    p.add_argument("certificate",type=Path)
    main(p.parse_args())
