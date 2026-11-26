"""Check saved directions, packed codes and a sample of full normal equations separately in FP64."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest


def audit(capture, fit, scratch, weights):
    metadata = json.loads(capture.read_text())
    fitted = json.loads(fit.read_text())
    if fitted["capture_sha256"] != digest(capture):
        raise ValueError("different calibration assets")
    rng = np.random.default_rng(143069)
    rows = []
    for layer, record in enumerate(fitted["layers"]):
        files = [scratch/f"{name}{layer}.npy" for name in ("input", "output")]
        if any(digest(path) != metadata["files"][path.name]["sha256"] for path in files):
            raise ValueError("calibration replay differs")
        x, y = [np.load(path, mmap_mode="r", allow_pickle=False) for path in files]
        path = weights/record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError("weights differ")
        columns = np.sort(rng.choice(x.shape[1], size=8, replace=False))
        with np.load(path, allow_pickle=False) as a:
            w = a["dense"][columns].astype(np.float64).T
            packed = a["packed"][columns]
            scale = a["scales"][columns].astype(np.float64)
            bases = [a[name].astype(np.float64) for name in ("left", "right")]
        j = np.arange(x.shape[1])
        byte = packed[:, j//128, (j%128)//2]
        codes = ((byte >> (4*(j%2))) & 15).astype(np.float64)-7
        q = codes * scale[:, j//128]
        tolerance = .501*scale[:,j//128] + .001*np.abs(w.T) + 1e-7
        if np.any(np.abs(q - w.T) > tolerance):
            raise ValueError("packed code falls outside independent rounding interval")
        residual = record["penalty"] * w
        cross = np.zeros_like(w)
        for start in range(0, len(x), 384):
            data = x[start:start+384].astype(np.float64)
            target = y[start:start+384, columns].astype(np.float64)
            cross += data.T @ target
            residual += data.T @ (data @ w-target)
        err = float(np.linalg.norm(residual)/np.linalg.norm(cross))
        orth = [float(np.max(np.abs(b.T@b - np.eye(b.shape[1])))) for b in bases]
        if err > .002 or max(orth) > .002:
            raise ValueError("saved FP16 regression or basis reconstruction differs")
        rows.append(dict(layer=layer,checked_output_columns=columns.tolist(),packed_values=int(q.size),
                         relative_fp64_normal_residual=err,max_basis_gram_error=orth))
    return dict(capture_sha256=digest(capture),fit_sha256=digest(fit),layers=rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","fit","scratch","weights"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.capture,a.fit,a.scratch,a.weights),indent=2,allow_nan=False))
