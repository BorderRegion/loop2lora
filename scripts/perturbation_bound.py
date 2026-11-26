"""Bound the full-vocabulary KL reachable with each pair of measured odd/even directions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from logit_direction import digest, read


B = 8.
ARMS = {"endpoint": (0, 1), "attention": (2, 3), "scrambled": (4, 5),
        "joint": (0, 1, 2, 3), "joint_scrambled": (0, 1, 4, 5)}


def fit(features, logq, logp, p, base_kl, gold):
    centered = np.ascontiguousarray(features - p @ features)
    def objective(beta):
        logits = logq + centered @ beta
        z = logsumexp(logits)
        return z, np.exp(logits - z) @ centered
    d = centered.shape[1]
    opt = minimize(objective, np.zeros(d), jac=True, method="L-BFGS-B", bounds=[(-B, B)] * d,
                   options={"gtol": 1e-9, "ftol": 5e-15, "maxiter": 120})
    beta = opt.x
    z, grad = objective(beta)
    direct = logq + centered @ beta - z
    upper = float(p @ (logp - direct))
    if abs(upper - base_kl - z) > 2e-9 or upper > base_kl + 1e-8:
        raise ValueError("tilted KL did not match direct evaluation")
    # A tangent plane to convex J lower-bounds J on the entire box, including its boundary.
    gap = max(0., float(B * np.abs(grad).sum() + grad @ beta))
    lower = max(0., upper - gap - 5e-10)
    if upper - lower > .00020 or np.abs(beta).max() > B + 1e-12:
        raise RuntimeError(f"uncertified optimum {opt.message!s} with gap {upper - lower:g}")
    return dict(upper=upper, lower=lower, beta=beta.tolist(), chosen=int(direct.argmax()),
                nll=-float(direct[gold]), saturated=int((np.abs(beta) >= B-1e-6).sum()), evals=opt.nfev)


def unpack(bits):
    if bits.dtype != np.uint16:
        raise ValueError("expected lossless BF16 storage")
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def doc_results(task, scratch, old_scratch):
    doc, rows = task
    measured_path, native_path = scratch / doc["file"], old_scratch / doc["old_file"]
    if digest(measured_path) != doc["file_sha256"] or digest(native_path) != doc["old_sha256"]:
        raise ValueError("capture checksum mismatch")
    measured = np.load(measured_path, allow_pickle=False, mmap_mode="r")
    with np.load(native_path, allow_pickle=False) as f:
        native = f["bits"][::2]
    if measured.shape != (7, len(rows), 65536) or native.shape != (len(rows), 3, 65536):
        raise ValueError("selected vocabulary dimensions differ")
    output = []
    for j, row in enumerate(rows):
        targets = row["native"]
        logq, logp = unpack(native[j, 1]), unpack(native[j, 2])
        logq -= logsumexp(logq)
        logp -= logsumexp(logp)
        p = np.exp(logp)
        j0 = float(p @ (logp - logq))
        if (abs(j0 - targets["native4"]["kl"]) > 1e-5
            or int(logq.argmax()) != targets["native4"]["chosen"]
            or int(logp.argmax()) != targets["native8"]["chosen"]):
            raise ValueError("changed native control")
        obs = unpack(measured[:, j])
        cols = []
        for plus, minus in zip(obs[1::2], obs[2::2], strict=True):
            cols.extend([.5 * (plus - minus), .5 * (plus + minus) - obs[0]])
        cols = np.column_stack(cols)
        arms = {name: fit(cols[:, indices], logq, logp, p, j0, row["target"])
                for name, indices in ARMS.items()}
        for joint, sub in (("joint", "attention"), ("joint_scrambled", "scrambled")):
            if arms[joint]["lower"] > min(arms[sub]["upper"], arms["endpoint"]["upper"]) + 2e-8:
                raise ValueError("nested score space has an impossible optimum")
        output.append(dict(kind="position", corpus=doc["corpus"], i=doc["i"], t=row["t"],
                           target=row["target"], native=targets, arms=arms))
    return output


def run(args):
    started = perf_counter()
    cap, old = read(args.capture), read(args.reference)
    if cap[-1].get("positions") != 448 or cap[0]["capture_sha256"] != old[0]["capture_sha256"]:
        raise ValueError("incomplete or incompatible panel")
    prior = {(r["corpus"], r["i"], r["t"]): r for r in old if r["kind"] == "position"}
    tasks = [(doc, [prior[doc["corpus"], doc["i"], t] for t in doc["positions"]]) for doc in cap[1:-1]]
    process = partial(doc_results, scratch=args.scratch, old_scratch=args.old_scratch)
    with args.output.open("x", buffering=1) as f, ProcessPoolExecutor(max_workers=4) as pool:
        def write(**r):
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        write(kind="setup", revision=cap[0]["revision"], wiki_revision=cap[0]["wiki_revision"],
              capture_sha256=digest(args.capture), reference_sha256=digest(args.reference),
              bounds=[-B, B], numpy=np.__version__, processes=4)
        count = 0
        for part in pool.map(process, tasks):
            for r in part:
                write(**r)
            count += len(part)
        if count != 448:
            raise ValueError("incorrect position count")
        write(kind="complete", positions=count, seconds=perf_counter() - started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "reference", "scratch", "old_scratch", "output"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
