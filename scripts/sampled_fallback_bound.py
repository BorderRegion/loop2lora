"""Certify the best possible read ratio for routing among measured outputs with free sampled loops."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron

from logit_direction import digest
from residual_source_budget import fit_one, rational_bounds
from stable_depth_decisions import DOMAINS, align, keys


def menus(root):
    files = [root/"192"/"positions.npz",root/"202"/"positions.npz",root/"204"/"positions.npz",
             root/"204"/"full-width-positions.npz",root/"183"/"summary.json",root/"204"/"preflight.json",
             root/"204"/"full-width-preflight.json"]
    panel,original,narrow,wide = [dict(np.load(p,allow_pickle=False)) for p in files[:4]]
    fees = json.loads(files[4].read_text())["prices"]
    registered = [json.loads(p.read_text()) for p in files[5:]]
    native = [f"native{i}" for i in (5,6,7,8)]
    native_fee = [int(fees["q4_"+a[-1]]-fees["q4_5"]) for a in native]
    out = {}
    for d in DOMAINS:
        measured = list(registered[0][d]["ledger"]["costs"])+list(registered[1][d]["costs"])
        want = [a for a in keys(panel) if a[0]==d]
        arrays = {}
        for source,names in ((original,native),(narrow,[a for a in measured if not a.startswith("wide")]),
                             (wide,[a for a in measured if a.startswith("wide")])):
            ix = align(source,want)
            for name in names:
                endpoints = [name] if name.startswith("native") else [name[:-1]+str(t) for t in (6,8)]
                for a in endpoints:
                    arrays[a] = np.stack((source[a+"__kl"][ix],source[a+"__nll"][ix],
                                          source[a+"__top"][ix]!=source["teacher"][ix]),axis=-1).astype(np.float64)
        if len(arrays)!=20:
            raise ValueError("Different set of observations or fallbacks")
        target = arrays["native8"]
        limit = [sum((Fraction.from_float(float(v)) for v in col),Fraction(0)) for col in target.T]
        out[d] = {k:(np.stack([arrays[a] for a in labels],axis=1),limit,native_fee+[0]*(len(labels)-4),labels)
                  for k,labels in (("native",native),("with_free_samples",list(arrays)))}
    return out,int(fees["q4_5"]),int(fees["q4_8"]),files


def relaxed_multipliers(loss,limit,fees):
    n,k,_ = loss.shape
    sol = linprog(np.tile(np.array(fees)/1e9,n),A_ub=loss.transpose(2,0,1).reshape(3,-1),
                  b_ub=[float(x) for x in limit],A_eq=kron(eye(n),np.ones(k),format="csr"),b_eq=np.ones(n),
                  bounds=(0,None),method="highs")
    if not sol.success:
        raise ValueError(sol.message)
    return np.maximum(-sol.ineqlin.marginals,0.).tolist()


def audit(mode,root,witness):
    inputs,base,eight,files = menus(root)
    hashes = {str(p):digest(p) for p in files}
    if mode=="fit":
        result = {}
        for d,v in inputs.items():
            ordinary = fit_one(*v["native"][:3])
            lam = relaxed_multipliers(*v["with_free_samples"][:3])
            result[d] = dict(native=ordinary,with_free_samples=dict(multipliers=lam,choice=ordinary["choice"]))
        with witness.open("x") as f:
            print(json.dumps(dict(hashes=hashes,certificates=result),separators=(",",":"),allow_nan=False),file=f)
    record = json.loads(witness.read_text())
    if record["hashes"]!=hashes:
        raise ValueError("Changed rows or menu")
    domains = {}
    for d,v in inputs.items():
        bounds,detail = {},{}
        for name,(loss,limit,fees,arms) in v.items():
            cert = record["certificates"][d][name]
            lo,up,achieved = rational_bounds(loss,limit,fees,cert["multipliers"],cert["choice"])
            bounds[name] = lo,up
            detail[name] = dict(arms=arms,extra_fees=fees,required_mean=[float(x/len(loss)) for x in limit],
                                lower_extra_bytes=str(lo),feasible_extra_bytes=str(up),achieved_mean=achieved,
                                choices=dict(zip(arms,np.bincount(cert["choice"],minlength=len(arms)).tolist(),strict=True)))
        lower = base+bounds["with_free_samples"][0]
        same_power = (base+bounds["native"][1])/lower
        stock_ratio = eight/lower
        domains[d] = dict(menus=detail,minimum_total_bytes=float(lower),stock_eight_ratio_upper=float(stock_ratio),
                          matched_native_selector_ratio_upper=float(same_power),
                          stock_ratio_fraction=str(stock_ratio),matched_native_ratio_fraction=str(same_power))
    return dict(domains=domains,five_bytes=base,eight_bytes=eight,witness_sha=digest(witness),
                source_sha=digest(Path(__file__)),verifier_sha=digest(Path("scripts/residual_source_budget.py")))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","verify"))
    parser.add_argument("root",type=Path)
    parser.add_argument("witness",type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.mode,args.root,args.witness),indent=2,allow_nan=False))
