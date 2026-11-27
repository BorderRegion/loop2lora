"""Remove only the output-space constraint from the registered sampled-channel ridge."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import solve

from candidate_margins import FourBit
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from residual_transport import fingerprint
from sampled_core import dual, encode, indices, modules, sample_doc, teacher


@torch.inference_mode()
def main(args):
    start = perf_counter()
    narrow = json.loads(args.fit.read_text())
    records = [r for r in read(args.capture) if r.get("domain")=="fit"]
    if narrow["weights_sha"]!=digest(args.weights) or narrow["tokens"]!=[r["token_sha"] for r in records]:
        raise ValueError("Different calibration samples or sampled sites")
    banks = torch.load(args.weights,map_location="cpu",weights_only=True)
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    quant = FourBit(model)
    with quant.apply():
        setups = []
        for i,(bank,(_,out)) in enumerate(zip(banks,modules(model),strict=True)):
            index = indices(i,bank["index"],"musa")
            n,d = len(index),out.out_features
            setups.append((index,out.weight.index_select(1,index).contiguous(),
                           torch.zeros(n,n,device="musa"),torch.zeros(n,d,device="musa")))
        count = 0
        for rec in records:
            d = sample_doc(args.scratch,rec)
            freq = model.freqs_cis[:,:rec["positions"]]
            anchor = teacher(model,d,5,freq)
            for t in (6,7,8):
                for base,b,(index,_,xx,xy) in zip(anchor,teacher(model,d,t,freq),setups,strict=True):
                    x = (b.response.index_select(-1,index).float()-base.response.index_select(-1,index).float())[0]
                    y = (b.write.float()-base.write.float())[0]
                    xx += x.T@x
                    xy += x.T@y
                count += rec["positions"]
        if count!=narrow["depth_pairs"] or count!=23040:
            raise ValueError("Incomplete full-output calibration")
        fitted,metrics = [],[]
        for i,((_,native,xx,xy),bank) in enumerate(zip(setups,banks,strict=True)):
            gram = xx.cpu().double().numpy()/count
            std = np.sqrt(np.maximum(gram.diagonal(),1e-16))
            gram /= std[:,None]*std[None,:]
            gram.flat[::len(gram)+1] += .05
            rhs = xy.cpu().double().numpy()/count/std[:,None]
            rhs += .05*std[:,None]*native.T.cpu().double().numpy()
            coef = solve(gram,rhs,assume_a="pos",check_finite=True)
            normerr = float(np.linalg.norm(gram@coef-rhs)/np.linalg.norm(rhs))
            direct = torch.from_numpy((coef/std[:,None]).astype(np.float32)).to("musa")
            analysis = dual(bank["v"].to("musa"))
            old = bank["fit"].T.contiguous().to("musa").float()
            full = direct.T.contiguous().bfloat16()
            errors = [float((encode(x,analysis)-old).norm()/old.norm()) for x in (direct,full.T.float())]
            np.testing.assert_allclose([std.min(),std.max()],narrow["metrics"][i]["rms_range"],rtol=1e-6)
            if normerr>1e-8 or max(errors)>.012:
                raise ValueError(f"Projected unrestricted solve disagrees with the reduced solve at site {i}: {errors}")
            fitted.append(full.cpu())
            metrics.append(dict(site=i,shape=list(full.shape),sha=fingerprint(full),prior_sha=fingerprint(native),
                                normal_equation_relative=normerr,projection_relative=errors))
    with args.dense.open("xb") as f:
        torch.save(fitted,f)
    sync("musa")
    elapsed = perf_counter()-start
    peak = torch.musa.max_memory_allocated()
    if elapsed>90 or peak>30*2**30 or args.dense.stat().st_size>100*2**20:
        raise RuntimeError("Additional calibration exceeded the registered limit")
    files = [args.fit,args.weights,args.capture,args.protocol,args.preflight,Path(__file__),
             Path(__file__).with_name("sampled_core.py")]
    result = dict(revision=narrow["revision"],docs=len(records),positions=7680,pairs=count,metrics=metrics,
                  dense_sha=digest(args.dense),dense_bytes=args.dense.stat().st_size,seconds=elapsed,peak_bytes=peak,
                  hashes={str(p):digest(p) for p in files})
    with (args.out/"full-width-fit.json").open("x") as f:
        print(json.dumps(result,indent=2,allow_nan=False),file=f)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","scratch","protocol","preflight","fit","weights","dense","out"):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
