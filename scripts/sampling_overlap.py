"""Integrate shallow/deep sampling agreement and the best result of fixed-support logit edits."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from logit_direction import digest, read
from observed_successors_report import interval
from sparse_score_bound import largest, logprob


def gumbel_joint(p, q):
    # For token i the diagonal mass is p_i / sum_j max(p_j, (p_i/q_i) q_j).
    ratios = p / q
    order = np.argsort(ratios, kind="stable")
    prefix_q = np.cumsum(q[order])
    suffix_p = np.cumsum(p[order][::-1])[::-1]
    result = np.empty_like(p)
    result[order] = p[order] / (ratios[order] * prefix_q + np.r_[suffix_p[1:], 0.])
    return result


def best_on_support(p, q, selected):
    outside = np.ones(p.size, dtype=bool)
    outside[selected] = False
    if not outside.any():
        return 1.
    tail_p, tail_q = p[outside], q[outside]
    tail = tail_q * (tail_p.sum() / tail_q.sum())
    overlap = p[selected].sum() + np.minimum(tail_p, tail).sum()
    if abs(overlap - (1. - .5 * np.abs(tail_p - tail).sum())) > 2e-12:
        raise ValueError("tail TV and overlap disagree")
    return float(overlap)


def check_formula():
    rng = np.random.default_rng(150)
    for n in (2, 9, 27):
        p, q = rng.dirichlet(np.ones(n), size=2)
        for a, b in ((p, q), (q, p), (p, p)):
            direct = np.array([1 / np.maximum(a / ai, b / bi).sum() for ai, bi in zip(a, b, strict=True)])
            np.testing.assert_allclose(gumbel_joint(a, b), direct, rtol=3e-13)
            if n == 2 or a is b:
                np.testing.assert_allclose(direct.sum(), np.minimum(a, b).sum(), rtol=3e-13)
        np.testing.assert_allclose(best_on_support(p, q, np.arange(n)), 1.)
        np.testing.assert_allclose(best_on_support(p, q, []), np.minimum(p, q).sum(), atol=2e-13)
        selected = largest(q, n // 2)
        outside = np.ones(n, dtype=bool)
        outside[selected] = False
        optimum = best_on_support(p, q, selected)
        for mass in np.linspace(0., 1., 101):
            available = min(p[selected].sum(), 1. - mass)
            best = available + np.minimum(p[outside], mass * q[outside] / q[outside].sum()).sum()
            if best > optimum + 2e-13:
                raise ValueError("a feasible distribution exceeded the support bound")


def measure(capture_path, reference_path, scratch, output):
    started = perf_counter()
    check_formula()
    cap, ref = read(capture_path), read(reference_path)
    if cap[-1]["positions"] != 896 or ref[0]["capture_sha256"] != digest(capture_path):
        raise ValueError("wrong input panel")
    previous = {(r["corpus"], r["i"], r["t"]): r for r in ref[1:-1]}
    with output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=cap[0]["revision"], wiki_revision=cap[0]["wiki_revision"],
             wiki_test_sha256=cap[0]["wiki_test_sha256"], pg19_panel_sha256=cap[0]["pg19_panel_sha256"],
             capture_sha256=digest(capture_path), reference_sha256=digest(reference_path),
             temperature=1, shortlist=32, numpy=np.__version__)
        count = 0
        for doc in cap[1:-1]:
            source = scratch / doc["file"]
            if digest(source) != doc["file_sha256"]:
                raise ValueError(f"score checksum mismatch: {source.name}")
            with np.load(source, allow_pickle=False) as archive:
                raw = archive["bits"]
            if raw.dtype != np.uint16 or raw.shape != (len(doc["positions"]), 3, 65536):
                raise ValueError("unexpected native score shape")
            for step, bits in zip(doc["positions"], raw, strict=True):
                row = previous.pop((doc["corpus"], doc["i"], step))
                four, eight = (bits[[1, 2]].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                lp, lq = logprob(eight), logprob(four)
                p, q = np.exp(lp), np.exp(lq)
                if (p.min() <= 0 or q.min() <= 0 or abs(p @ (lp-lq) - row["native"]["native4"]["kl"]) > 1e-5
                        or int(four.argmax()) != row["native"]["native4"]["chosen"]
                        or int(eight.argmax()) != row["native"]["native8"]["chosen"]):
                    raise ValueError("native target mismatch")
                joint = gumbel_joint(p, q)
                for j in (int(four.argmax()), int(eight.argmax()), row["target"]):
                    exact = 1. / np.maximum(p / p[j], q / q[j]).sum()
                    if abs(exact - joint[j]) > 2e-12:
                        raise ValueError("sorted race disagrees with direct computation")
                shared = float(joint.sum())
                maximal = float(np.minimum(p, q).sum())
                oracle = best_on_support(p, q, largest(four, 32))
                if (abs(1. - .5 * np.abs(p - q).sum() - maximal) > 2e-12
                        or shared > maximal + 2e-12 or maximal > oracle + 2e-12 or oracle > 1. + 2e-12):
                    raise ValueError("coupling bounds out of order")
                emit(kind="position", corpus=doc["corpus"], i=doc["i"], t=step,
                     greedy_same=bool(four.argmax() == eight.argmax()), shared_gumbel=shared,
                     maximal=maximal, exact_top32=oracle)
                count += 1
        if previous or count != 896 or out.tell() > 2**20:
            raise ValueError("panel coverage or size mismatch")
        emit(kind="complete", positions=count, seconds=perf_counter()-started)


def summary(positions):
    data = read(positions)
    rows = data[1:-1]
    keys = {(r["corpus"], r["i"], r["t"]) for r in rows}
    if data[-1]["positions"] != len(keys) or len(keys) != len(rows) or len(rows) != 896:
        raise ValueError("incomplete or repeated sample")
    domains = {}
    for corpus in ("wiki_test", "pg19"):
        sample = [r for r in rows if r["corpus"] == corpus]
        docs = sorted({r["i"] for r in sample})
        a = {name: mean(r[name] for r in sample) for name in ("shared_gumbel", "maximal", "exact_top32")}
        a["perfect"] = 1.
        comparisons = {}
        for hi, lo in (("maximal", "shared_gumbel"), ("exact_top32", "maximal"), ("perfect", "maximal")):
            gains = [mean((1. if hi == "perfect" else r[hi]) - r[lo] for r in sample if r["i"] == i) for i in docs]
            comparisons[hi + "_over_" + lo] = dict(expected_tokens_ratio=(1+a[hi])/(1+a[lo]),
                                                   mean_agreement_gain=mean(gains), doc_interval=interval(gains))
        domains[corpus] = dict(positions=len(sample), documents=len(docs), greedy_matches=sum(r["greedy_same"] for r in sample),
                               agreement=a, comparisons=comparisons)
    return dict(revision=data[0]["revision"], positions_sha256=digest(positions), seconds=data[-1]["seconds"], corpora=domains)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("measure")
    for arg in ("capture_path", "reference_path", "scratch", "output"):
        run.add_argument(arg, type=Path)
    modes.add_parser("report").add_argument("positions", type=Path)
    args = parser.parse_args()
    if args.mode == "measure":
        measure(args.capture_path, args.reference_path, args.scratch, args.output)
    else:
        print(json.dumps(summary(args.positions), indent=2, allow_nan=False))
