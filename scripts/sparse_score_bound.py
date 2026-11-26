"""Globally bound forward KL after arbitrary edits to any K categorical logits."""

import argparse
import hashlib
import heapq
from itertools import combinations
import json
from math import exp, expm1, log
from pathlib import Path
from time import perf_counter

import numpy as np

from logit_direction import digest, read


TOL = .00020
CAPACITIES = (8, 32)


def positions(token_hash, length):
    return [start + int.from_bytes(hashlib.sha256(f"140/{token_hash}/{start//4}".encode()).digest(), "big") % 4
            for start in range(0, length, 4)]


def largest(x, k):
    threshold = np.partition(x, len(x) - k)[-k]
    above = np.flatnonzero(x > threshold)
    tied = np.flatnonzero(x == threshold)
    return np.concatenate((above, tied[:k - len(above)]))


def logprob(values):
    shifted = values - np.max(values)
    return shifted - log(np.exp(shifted).sum())


class Projection:
    def __init__(self, logp, logq):
        self.logp, self.logq = logp, logq
        self.p, self.q = np.exp(logp), np.exp(logq)
        self.parts = self.p * (logp - logq)
        self.base_kl = float(self.parts.sum())
        self.constant = self.parts - self.p

    def complement(self, distribution, selected):
        remaining = 1. - distribution[selected].sum()
        if remaining < .001:
            keep = np.ones(len(distribution), dtype=bool)
            keep[selected] = False
            remaining = distribution[keep].sum()
        return float(remaining)

    def fit(self, selected):
        p = self.complement(self.p, selected)
        q = self.complement(self.q, selected)
        kl0 = self.base_kl - self.parts[selected].sum()
        shift = log(p / q)
        return float(kl0 - p * shift), shift, p, q

    def optimum(self, k, tolerance=TOL):
        left = log(self.complement(self.p, largest(self.p, k)))
        right = -log(self.complement(self.q, largest(self.q, k)))
        best, best_ids = float("inf"), None
        evaluations = 0

        def evaluate(x):
            nonlocal best, best_ids, evaluations
            c = exp(x)
            ids = largest(self.constant - x * self.p + c * self.q, k)
            attainable, shift, p, q = self.fit(ids)
            if attainable < best:
                best, best_ids = attainable, ids
            evaluations += 1
            # g(exp(x)) as the optimum for this support plus its scalar divergence.
            return attainable + p * (shift - x) - p + c * q

        def interval(a, b, va, vb):
            lower = max(0., min(va, vb) - (b-a)**2 / 8. - 2e-11)
            # A tangent to -log(c) makes each summand affine in c. The minimum
            # over supports of affine functions is concave, with its interval
            # minimum at an endpoint. The logarithmic mean equalizes endpoint errors.
            width = b-a
            if width and lower < best - tolerance:
                ratio = expm1(width) / width
                error = log(ratio) + 1 / ratio - 1
                def trimmed_tangent(x):
                    c = exp(x)
                    ids = largest(self.constant - self.p*(x+error) + c*self.q, k)
                    opt, shift, p, q = self.fit(ids)
                    return opt + p*(shift-x-error) - p + c*q
                lower = max(lower, min(trimmed_tangent(a), trimmed_tangent(b)) - 2e-11)
            return lower, a, b, va, vb

        at0 = evaluate(0.)
        pending = [interval(left, 0., evaluate(left), at0), interval(0., right, at0, evaluate(right))]
        heapq.heapify(pending)
        while best - pending[0][0] > tolerance:
            _, a, b, va, vb = heapq.heappop(pending)
            mid = (a+b) * .5
            value = evaluate(mid)
            heapq.heappush(pending, interval(a, mid, va, value))
            heapq.heappush(pending, interval(mid, b, value, vb))
            if evaluations > 400:
                raise ValueError("uncertified search exceeded the evaluation cap")
        return best_ids, min(best, pending[0][0]), evaluations

    def exact_scores(self, ids, gold):
        optimum, shift, _, _ = self.fit(ids)
        fitted = self.logq + shift
        fitted[ids] = self.logp[ids]
        kl = float(self.p @ (self.logp - fitted))
        if abs(kl - optimum) > 2e-10 or abs(np.exp(fitted).sum() - 1.) > 1e-9:
            raise ValueError("conditional distribution disagrees with support formula")
        return dict(kl=kl, chosen=int(fitted.argmax()), nll=-float(fitted[gold]))


def check():
    rng = np.random.default_rng(140)
    tests = 0
    for v in (6, 9, 11):
        for scale in (.2, 1, 4):
            for k in (1, 2, 3):
                for repetition in range(3):
                    p, q = rng.normal(size=(2, v)) * scale
                    if repetition == 0:
                        p[1:3], q[1:3] = p[0], q[0]
                    if repetition == 1 and scale == .2:
                        p = q.copy()
                    obj = Projection(logprob(p), logprob(q))
                    ids, lower, _ = obj.optimum(k, 1e-7)
                    exhaustive = min(obj.fit(list(s))[0] for s in combinations(range(v), k))
                    actual = obj.exact_scores(ids, 0)["kl"]
                    if not lower-1e-9 <= exhaustive <= actual+1e-9 or actual-lower > 1.001e-7:
                        raise ValueError("global bracket failed exhaustive enumeration")
                    tests += 1
    print(f"{tests} exhaustive finite-vocabulary cases verified")


def from_bits(bits):
    return np.left_shift(bits.astype(np.uint32), 16).view(np.float32).astype(np.float64)


def analyze_row(logits, counts, gold, natives):
    l3, l4, l8 = (logprob(x) for x in logits)
    obj = Projection(l8, l4)
    if abs(obj.base_kl - natives["native4"]["kl"]) > 1e-5 or int(l8.argmax()) != natives["native8"]["chosen"]:
        raise ValueError("captured score distribution differs from native reference")
    drift = l4 - l3
    observed_divergence = obj.q * drift - obj.q + np.exp(l3)
    teacher_divergence = obj.parts - obj.p + obj.q
    vocab = np.arange(len(l4))
    rank_order = np.lexsort((vocab, -l4))
    ranks = np.empty_like(rank_order)
    ranks[rank_order] = np.arange(1, len(rank_order)+1)
    counts_order = np.lexsort((vocab, -l4, -(obj.q * counts**2)))
    sizes = {}
    for k in CAPACITIES:
        best, lower, evaluations = obj.optimum(k)
        methods = {}
        for name, ids in (("current", rank_order[:k]), ("drift", largest(observed_divergence, k)),
                          ("history", counts_order[:k]), ("teacher_at_one", largest(teacher_divergence, k)), ("best", best)):
            r = obj.exact_scores(ids, gold)
            r["overlap"] = len(np.intersect1d(best, ids))
            if name in ("current", "drift", "history"):
                actual = l4.copy()
                actual[ids] += drift[ids]
                lp = logprob(actual)
                r["extrapolated"] = dict(kl=float(obj.p @ (l8-lp)), chosen=int(lp.argmax()), nll=-float(lp[gold]))
            methods[name] = r
        attained = methods["best"]["kl"]
        if attained - lower > TOL + 1e-9 or any(r["kl"] < lower-1e-9 for r in methods.values()):
            raise ValueError("feasible score outside global interval")
        sizes[k] = dict(methods=methods, lower=lower, evaluations=evaluations,
                        ids=best.tolist(), ranks=ranks[best].tolist())
    if sizes[32]["methods"]["best"]["kl"] > sizes[8]["methods"]["best"]["kl"] + TOL:
        raise ValueError("increasing support size worsened the bounded minimum")
    return sizes


def solve(args):
    started = perf_counter()
    panel, ref = read(args.capture), read(args.reference)
    if panel[-1].get("positions") != 896 or panel[0]["reference_sha256"] != digest(args.reference):
        raise ValueError("different source capture")
    docs = {(r["corpus"], r["i"]): r for r in ref if r["kind"] == "document"}
    native = {(r["corpus"], r["i"], r["arm"]): r for r in ref if r["kind"] == "arm" and r["arm"].startswith("native")}
    total = 0
    with args.output.open("x", buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
        emit(kind="setup", revision=panel[0]["revision"], capture_sha256=digest(args.capture),
             reference_sha256=digest(args.reference), tolerance=TOL, numpy=np.__version__)
        for doc in panel[1:-1]:
            key = (doc["corpus"], doc["i"])
            source = docs[key]
            if doc["positions"] != positions(source["token_sha256"], len(source["labels"])):
                raise ValueError("non-prespecified positions")
            path = args.scratch / doc["file"]
            if digest(path) != doc["file_sha256"]:
                raise ValueError("score archive differs")
            with np.load(path, allow_pickle=False) as pack:
                bits = pack["bits"]
            if bits.dtype != np.uint16 or bits.shape != (len(doc["positions"]), 3, 65536):
                raise ValueError("bad score array")
            counts = np.zeros(65536, dtype=int)
            last = 0
            for t, v in zip(doc["positions"], bits, strict=True):
                for s in range(last, t):
                    counts[source["labels"][s]] += 1
                    counts[native[(*key, "native4")]["chosen"][s]] -= 1
                last = t
                controls = {f"native{d}": {m: native[(*key,f"native{d}")][m][t] for m in ("kl","chosen","nll")}
                            for d in (4,5,6,8)}
                record = analyze_row(from_bits(v), counts, source["labels"][t], controls)
                emit(kind="position", corpus=key[0], i=key[1], t=t, target=source["labels"][t], native=controls, sizes=record)
                total += 1
            if file.tell() > 5 * 2**20:
                raise ValueError("evidence above limit")
        if total != 896:
            raise ValueError("different sample size")
        emit(kind="complete", positions=total, seconds=perf_counter()-started)


def audit(args):
    """Recheck selected real vocabularies on a uniform grid, without the adaptive solver."""
    results = read(args.results)
    raw = {(r["corpus"], r["i"], r["t"]):r for r in results if r["kind"]=="position"}
    capture = read(args.capture)
    checked = []
    for doc in (r for r in capture if r["kind"]=="document" and r["i"]==0):
        path = args.scratch/doc["file"]
        if digest(path) != doc["file_sha256"]:
            raise ValueError("different verification input")
        with np.load(path,allow_pickle=False) as stored:
            bits = stored["bits"]
        for index in (0,len(bits)//2,len(bits)-1):
            t = doc["positions"][index]
            pair = from_bits(bits[index,1:])
            lq,lp = pair - np.logaddexp.reduce(pair,axis=1)[:,None]
            q,p = np.exp(lq),np.exp(lp)
            for k in CAPACITIES:
                a,b = log(np.sort(p)[:-k].sum()),-log(np.sort(q)[:-k].sum())
                steps = max(1,int(np.ceil((b-a)/.024)))
                best_grid = float("inf")
                for x in np.linspace(a,b,steps+1):
                    costs = p * ((lp-lq)-x) - p + q*exp(x)
                    kept = np.partition(costs,len(p)-k)[:-k]
                    best_grid = min(best_grid,float(kept.sum()))
                mesh_lower = best_grid-((b-a)/steps)**2/8-2e-11
                r = raw[doc["corpus"],0,t]["sizes"][str(k)]
                achieved = r["methods"]["best"]["kl"]
                if r["lower"] > best_grid+1e-9 or achieved < mesh_lower-1e-9:
                    raise ValueError("adaptive and independent uniform intervals disagree")
                checked.append(dict(corpus=doc["corpus"],i=0,t=t,k=k,steps=steps,
                                    mesh_lower=mesh_lower,mesh_upper=best_grid,lower=r["lower"],feasible=achieved))
    print(json.dumps(dict(results_sha256=digest(args.results),checks=checked),indent=2,allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check")
    run = sub.add_parser("solve")
    for arg in ("capture", "reference", "scratch", "output"):
        run.add_argument(arg, type=Path)
    verify = sub.add_parser("audit")
    for arg in ("capture","results","scratch"):
        verify.add_argument(arg,type=Path)
    args = parser.parse_args()
    if args.mode == "check":
        check()
    elif args.mode == "audit":
        audit(args)
    else:
        solve(args)
