"""Compute exact best-scalar displacement bounds using saved states and no accelerator."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from logit_direction import digest, read


def bf16_values(words):
    return (words.astype(np.uint32)<<16).view(np.float32).astype(np.float64)


def main(args):
    start = perf_counter()
    manifest = read(args.capture)
    rows = []
    normal_error = 0.
    for rec in manifest[1:-1]:
        d = rec["domain"]
        if d not in ("wiki_test","pg19"):
            continue
        path = args.scratch/rec["file"]
        if digest(path)!=rec["sha"]:
            raise ValueError("Trajectory changed")
        n = rec["positions"]
        row = dict(domain=np.full(n,d),document=np.full(n,rec["i"],np.int16),position=np.arange(n,dtype=np.int16))
        with np.load(path,allow_pickle=False) as f:
            anchor = bf16_values(f["h5"])
            step = (anchor-bf16_values(f["h4"])).reshape(n,55,96)
            denom = np.einsum("ngi,ngi->ng",step,step)
            for k in (6,7,8):
                goal = (bf16_values(f[f"h{k}"])-anchor).reshape(n,55,96)
                energy = np.einsum("ngi,ngi->n",goal,goal)
                dot = np.einsum("ngi,ngi->ng",step,goal)
                group = np.divide(dot,denom,out=np.zeros_like(dot),where=denom>0)
                ds = denom.sum(-1)
                alpha = np.divide(dot.sum(-1),ds,out=np.zeros_like(ds),where=ds>0)
                err = goal-group[:,:,None]*step
                normal = np.einsum("ngi,ngi->ng",err,step)
                normal_error = max(normal_error,float((np.abs(normal)/(1+np.abs(dot))).max()))
                residual = np.einsum("ngi,ngi->n",err,err)
                group_saved = (dot*group).sum(-1)
                single_saved = alpha*dot.sum(-1)
                direct = np.square(goal-alpha[:,None,None]*step).sum(axis=(1,2))
                np.testing.assert_allclose(residual,energy-group_saved,rtol=1e-11,atol=1e-9)
                np.testing.assert_allclose(direct,energy-single_saved,rtol=1e-11,atol=1e-9)
                row.update({f"energy{k}":energy,f"one{k}":single_saved,f"group{k}":group_saved,f"alpha{k}":alpha})
        rows.append(row)
    packed = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if len(packed["domain"])!=3584 or normal_error>1e-10:
        raise ValueError("Incomplete or inaccurate projection")
    path = args.out/"direction.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**packed)
    summary = {}
    for d in ("wiki_test","pg19"):
        sel = packed["domain"]==d
        summary[d] = {}
        for t in (6,7,8):
            energy = packed[f"energy{t}"][sel].sum()
            summary[d][t] = {k:packed[f"{k}{t}"][sel].sum()/energy for k in ("one","group")}
            summary[d][t]["median_alpha"] = float(np.median(packed[f"alpha{t}"][sel]))
    with (args.out/"direction.json").open("x") as f:
        print(json.dumps(dict(domains=summary,positions=len(packed["domain"]),normal_error=normal_error,
                              seconds=perf_counter()-start,device="CPU float64",rows_sha=digest(path),
                              capture_sha=digest(args.capture),source_sha=digest(Path(__file__))),indent=2),file=f)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("capture","scratch","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
