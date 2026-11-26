"""Fit a full-channel diagonal predictor and a rank-64 cross-channel residual from actual sensors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from logit_direction import digest


BASE = ("now", "old", "fresh")
PHYSICAL = BASE + ("physical_odd", "physical_even")
SIGNED = BASE + ("signed_odd", "signed_even")
ARMS = {"plain": BASE, "motion": PHYSICAL, "scrambled": SIGNED, "late": PHYSICAL}
RANK = 64
RIDGE = .1


def basis(y, seed):
    rng = np.random.default_rng(seed)
    probes = rng.normal(size=(len(y), RANK+16)).astype(np.float32)
    q = np.linalg.qr((y.T @ probes).astype(np.float64), mode="reduced")[0].astype(np.float32)
    q = np.linalg.qr((y.T @ (y @ q)).astype(np.float64), mode="reduced")[0].astype(np.float32)
    sketch = (y @ q).astype(np.float64)
    _, v = np.linalg.eigh(sketch.T @ sketch)
    u = (q @ v[:, :-RANK-1:-1].astype(np.float32)).copy()
    if np.abs(u.T @ u - np.eye(RANK)).max() > 2e-5:
        raise ValueError("target basis lost orthogonality")
    return u


def channel_fit(x, names, y):
    n, d = y.shape
    k = len(names)
    gram = np.empty((d, k, k), dtype=np.float64)
    rhs = np.empty((d, k), dtype=np.float64)
    for i, first in enumerate(names):
        for j in range(i+1):
            prod = np.einsum("nd,nd->d", x[first], x[names[j]]) / n
            gram[:, i, j] = gram[:, j, i] = prod
        rhs[:, i] = np.einsum("nd,nd->d", x[first], y) / n
    gram[:, np.arange(k), np.arange(k)] += RIDGE
    coeff = np.linalg.solve(gram, rhs[..., None])[..., 0].T.astype(np.float32)
    residual = y.copy()
    for name, gain in zip(names, coeff, strict=True):
        residual -= x[name] * gain
    return coeff, residual


def run(args):
    started = perf_counter()
    meta = json.loads(args.calibration.read_text())
    x, centers, scales = {}, {}, {}
    targets = {}
    for filename, info in meta["files"].items():
        path = args.scratch/filename
        if digest(path) != info["sha256"]:
            raise ValueError(f"changed calibration array {filename}")
        name = path.stem
        a = np.load(path, allow_pickle=False).astype(np.float32)
        centers[name] = a.mean(0, dtype=np.float64).astype(np.float32)
        a -= centers[name]
        if name.startswith("target_"):
            targets[name] = a
        else:
            scales[name] = np.maximum(np.sqrt(np.einsum("nd,nd->d", a, a) / len(a)), 1e-6)
            x[name] = a / scales[name]
    n, d = targets["target_mid"].shape
    if (n, d) != (4608, 5280):
        raise ValueError("unexpected calibration shape")

    def kernel(names):
        value = np.zeros((n, n), dtype=np.float32)
        for name in names:
            value += (x[name] @ x[name].T) / d
        return value

    base = kernel(BASE)
    enhanced = {"motion": base + kernel(PHYSICAL[len(BASE):]), "scrambled": base + kernel(SIGNED[len(BASE):])}
    matrices = {"plain": base, "late": enhanced["motion"], **enhanced}
    saved = {"mid_basis": basis(targets["target_mid"], 1511), "end_basis": basis(targets["target_end"], 1512)}
    diagnostics = {}
    for arm, names in ARMS.items():
        where = "end" if arm == "late" else "mid"
        y = targets["target_"+where]
        u = saved[where+"_basis"]
        gains, residual = channel_fit(x, names, y)
        coordinates = residual @ u
        gram = matrices[arm] / len(names)
        gram.flat[::n+1] += RIDGE
        alpha = cho_solve(cho_factor(gram, check_finite=False), coordinates, check_finite=False)
        predicted_coords = np.zeros_like(coordinates)
        weight_list = []
        for name in names:
            weight = (x[name].T @ alpha) / (d*len(names))
            predicted_coords += x[name] @ weight
            weight_list.append(weight)
        normal_error = np.linalg.norm(predicted_coords + RIDGE*alpha - coordinates) / np.linalg.norm(coordinates)
        if not np.isfinite(normal_error) or normal_error > .003:
            raise ValueError(f"ridge equation residual {arm} {normal_error:g}")
        saved[arm+"_weights"] = np.stack(weight_list)
        saved[arm+"_gain"] = gains
        saved[arm+"_mean"] = np.stack([centers[name] for name in names])
        saved[arm+"_scale"] = np.stack([scales[name] for name in names])
        saved[arm+"_bias"] = centers["target_"+where]
        correction = residual - predicted_coords @ u.T
        denominator = float(np.vdot(y.ravel(), y.ravel()))
        diagnostics[arm] = dict(normal_relative=float(normal_error),
            corrected_relative_sq=float(np.vdot(correction.ravel(), correction.ravel()))/denominator,
            diagonal_relative_sq=float(np.vdot(residual.ravel(), residual.ravel()))/denominator,
            inference_parameter_bytes=sum(saved[arm+key].nbytes for key in ("_weights","_gain","_mean","_scale","_bias"))+u.nbytes)
    with args.weights.open("xb") as f:
        np.savez(f, **saved)
    result = dict(revision=meta["revision"], calibration_sha256=digest(args.calibration),
                  weights_sha256=digest(args.weights), shapes={k:list(v.shape) for k,v in saved.items()},
                  numpy=np.__version__, rank=RANK, ridge=RIDGE, training=diagnostics, seconds=perf_counter()-started)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration", "scratch", "weights", "output"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
