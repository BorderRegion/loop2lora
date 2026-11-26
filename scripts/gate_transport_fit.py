"""Fit a dense paired FFN response and two calibration subspaces, with real four-bit packing."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg

from logit_direction import digest

RANK = 128
GROUP = 128
RIDGE = .05


def pack(matrix, group=GROUP):
    width = matrix.shape[1]
    pad = (-width) % group
    stripes = np.pad(matrix, ((0, 0), (0, pad))).reshape(len(matrix), -1, group)
    scale = (np.abs(stripes).max(axis=2) / 7).astype(np.float16)
    safe_scale = np.where(scale > 0, scale, 1).astype(np.float32)
    quantized = np.clip(np.rint(stripes / safe_scale[:, :, None]), -7, 7).astype(np.int8)
    codes = (quantized + 7).astype(np.uint8)
    packed = codes[:, :, ::2] | (codes[:, :, 1::2] << 4)
    return packed, scale


def unpack(packed, scale, width):
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*scale.shape, -1)
    if np.any(codes == 15):
        raise ValueError("invalid four-bit response code")
    recovered = (codes.astype(np.float32) - 7) * scale[:, :, None].astype(np.float32)
    return np.ascontiguousarray(recovered.reshape(len(packed), -1)[:, :width])


def subspace(rows, rank, rng):
    sketch = min(rows.shape[1], rank+32)
    q = rng.standard_normal((rows.shape[1], sketch), dtype=np.float32)
    for _ in range(3):
        q = linalg.qr(rows.T @ (rows @ q), mode="economic", check_finite=False)[0]
    # Nearby eigenvalues require more precision for orthogonal Ritz vectors.
    reduced = (rows @ q).astype(np.float64)
    values, basis = linalg.eigh(reduced.T @ reduced, check_finite=False)
    use = basis[:, -rank:][:, ::-1]
    directions = np.ascontiguousarray(q @ use.astype(np.float32))
    if np.abs(directions.T @ directions - np.eye(rank)).max() > 4e-5:
        raise ValueError("calibration subspace is not orthonormal")
    return directions, float(values[-rank:].astype(np.float64).sum()/np.einsum("nd,nd->", rows, rows, dtype=np.float64))


def regression(x, y):
    gram = x.T @ x
    cross = x.T @ y
    if not np.isfinite(gram).all() or not np.isfinite(cross).all():
        raise ValueError("nonfinite calibration moments")
    penalty = float(RIDGE * gram.trace(dtype=np.float64) / len(gram))
    gram.flat[::len(gram)+1] += penalty
    factor = linalg.cho_factor(gram, lower=True, check_finite=False)
    weights = linalg.cho_solve(factor, cross, check_finite=False)
    rel = float(linalg.norm(gram @ weights - cross)/linalg.norm(cross))
    if not rel < 2e-5:
        raise ValueError(f"ridge residual {rel}")
    return weights, penalty, rel


def check():
    rng = np.random.default_rng(143)
    x = rng.normal(size=(75, 37)).astype(np.float32)
    y = rng.normal(size=(75, 23)).astype(np.float32)
    weights, penalty, _ = regression(x, y)
    augmented = np.vstack((x, np.sqrt(penalty)*np.eye(x.shape[1])))
    target = np.vstack((y, np.zeros((x.shape[1], y.shape[1]))))
    direct = np.linalg.lstsq(augmented, target, rcond=None)[0]
    if not np.allclose(weights, direct, atol=2e-6):
        raise ValueError("ridge and augmented least squares differ")
    matrix = weights.T
    matrix[0] = 0
    packed, scale = pack(matrix, 8)
    restored = unpack(packed, scale, matrix.shape[1])
    for i in range(len(matrix)):
        for j in range(matrix.shape[1]):
            byte = int(packed[i, j//8, (j%8)//2])
            scalar = ((byte >> (4*(j%2)) & 15)-7) * float(scale[i, j//8])
            if restored[i,j] != scalar or abs(scalar-matrix[i,j]) > float(scale[i,j//8])*.503 + 1e-7:
                raise ValueError("scalar four-bit decoder differs")
    directions, _ = subspace(x, 8, rng)
    expected = np.linalg.svd(x, full_matrices=False)[2][:8].T
    if np.max(np.abs(directions@directions.T-expected@expected.T)) > 2e-5:
        raise ValueError("subspace differs from exact small-matrix SVD")
    print("ridge, exact small-matrix subspace and scalar four-bit decoding checked", flush=True)


def fit(args):
    start = perf_counter()
    meta = json.loads(args.capture.read_text())
    if meta["calibration_positions"] != 9216 or meta["hidden"] != 5280:
        raise ValueError("unpriced response geometry")
    rng = np.random.default_rng(143)
    args.weights.mkdir(exist_ok=False)
    records = []
    for layer in range(4):
        def load(part):
            source = args.scratch/f"{part}{layer}.npy"
            if digest(source) != meta["files"][source.name]["sha256"]:
                raise ValueError("calibration activations differ")
            return np.load(source, allow_pickle=False).astype(np.float32)
        x = load("input")
        y = load("output")
        full, penalty, error = regression(x, y)
        u, x_energy = subspace(x, RANK, rng)
        v, y_energy = subspace(y, RANK, rng)
        small = (u.T @ full) @ v
        packed, scales = pack(full.T)
        path = args.weights/f"layer{layer}.npz"
        np.savez(path, left=u.astype(np.float16), right=v.astype(np.float16), small=small.astype(np.float16),
                 packed=packed, scales=scales, dense=full.T.astype(np.float16))
        dense4 = unpack(packed, scales, x.shape[1])
        packing_error = float(linalg.norm(dense4 - full.T)/linalg.norm(full))
        dense_error = float(linalg.norm(x @ full-y)**2 / linalg.norm(y)**2)
        records.append(dict(file=path.name, sha256=digest(path), bytes=path.stat().st_size,
                            packed_bytes=packed.nbytes+scales.nbytes, penalty=penalty,
                            relative_normal_equation_error=error, x_energy=x_energy, y_energy=y_energy,
                            dense_train_error_fraction=dense_error, relative_packing_error=packing_error))
        print("fitted layer", layer, round(perf_counter()-start,1), flush=True)
        del x, y, full, dense4, packed, scales
    if sum(r["packed_bytes"] for r in records) > 97_497_266:
        raise ValueError("paid response exceeds native-depth byte budget")
    files = list(args.weights.glob("*"))+list(args.scratch.glob("*"))
    if sum(p.stat().st_size for p in files) > 1.5*2**30:
        raise ValueError("scratch cap exceeded")
    with args.output.open("x") as f:
        json.dump(dict(capture_sha256=digest(args.capture), protocol_sha256=meta["protocol_sha256"], rank=RANK,
                       group=GROUP, ridge=RIDGE, layers=records, seconds=perf_counter()-start,
                       scratch_bytes=sum(p.stat().st_size for p in files)), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "scratch", "weights", "output"):
        p.add_argument(name, type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        fit(args)
