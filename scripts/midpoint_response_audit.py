"""Independently evaluate the primal ridge equations with double-precision training rows."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest
from midpoint_response_fit import ARMS, RIDGE


def audit(calibration, fit, scratch, weights):
    meta, trained = (json.loads(p.read_text()) for p in (calibration, fit))
    if digest(weights)!=trained["weights_sha256"] or digest(calibration)!=trained["calibration_sha256"]:
        raise ValueError("fit identity mismatch")
    source = {}
    for file, desc in meta["files"].items():
        p = scratch/file
        if digest(p)!=desc["sha256"]:
            raise ValueError("calibration array differs")
        source[p.stem] = np.load(p, mmap_mode="r", allow_pickle=False)
    n,d = source["now"].shape
    rng = np.random.default_rng(151500)
    dims = rng.choice(d, 41, replace=False)
    axes = rng.choice(64, 11, replace=False)
    result = {}
    with np.load(weights, allow_pickle=False) as pack:
        for key in pack.files:
            if not np.isfinite(pack[key]).all():
                raise ValueError("nonfinite stored weights")
        for name, fields in ARMS.items():
            loc = "end" if name=="late" else "mid"
            u = pack[loc+"_basis"][:,axes].astype(np.float64)
            w = pack[name+"_weights"][:,:,axes].astype(np.float64)
            g = pack[name+"_gain"].astype(np.float64)
            offset, scale = (pack[name+k].astype(np.float64) for k in ("_mean","_scale"))
            bias = pack[name+"_bias"].astype(np.float64)
            observed = np.zeros((len(fields), len(dims),len(axes)))
            rhs = np.zeros_like(observed)
            for left in range(0,n,96):
                cut = slice(left,left+96)
                y = source["target_"+loc][cut].astype(np.float64) - bias
                all_scores = np.zeros((len(y),len(axes)))
                pieces = []
                for i,key in enumerate(fields):
                    x = (source[key][cut].astype(np.float64)-offset[i])/scale[i]
                    y -= x * g[i]
                    all_scores += x @ w[i]
                    pieces.append(x[:,dims])
                target_coords = y @ u
                for i,piece in enumerate(pieces):
                    rhs[i] += piece.T @ target_coords
                    observed[i] += piece.T @ (all_scores-target_coords)
            regularizer = RIDGE*d*len(fields)*w[:,dims,:]
            residual = np.linalg.norm(observed+regularizer) / np.linalg.norm(rhs)
            if residual > .0002:
                raise ValueError(f"independent primal equations disagree: {name} {residual:g}")
            result[name] = float(residual)
    return dict(calibration_sha256=digest(calibration), fit_sha256=digest(fit), weights_sha256=digest(weights),
                positions=n, channels=dims.tolist(), axes=axes.tolist(), relative_primal_equations=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration","fit","scratch","weights"):
        parser.add_argument(key,type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
