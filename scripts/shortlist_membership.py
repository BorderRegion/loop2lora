"""Price the exact fixed-tilt solution with a shallow shortlist and one indivisible tail."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from logit_direction import digest, read
from quantized_membership_report import at_budget, raw_metrics, summarize, vocab_rows
from source_additivity import min_cost
from sparse_score_bound import logprob


SIZES = (2, 4, 8, 16, 32, 64, 128, 256)
EXTRA_BYTES = 65_733_248


def gain(p, q, delta):
    return delta * q - np.log1p(np.expm1(delta) * p)


def optimal_mask(p, q, delta):
    order = np.argsort(-(np.log(q) - np.log(p)), kind="stable")
    gains = gain(p[order].cumsum(), q[order].cumsum(), delta)
    gains[-1] = 0.
    included = np.zeros(len(p), dtype=bool)
    best = int(gains.argmax())
    if gains[best] > 0:
        included[order[:best+1]] = True
    return included


def check_exhaustive():
    rng = np.random.default_rng(187)
    worst = 0.
    for size in range(2, 11):
        for _ in range(6):
            p, q = rng.dirichlet(np.ones(size), size=2)
            delta = rng.uniform(.1, 4.)
            masks = (np.arange(2**size)[:, None] >> np.arange(size)) & 1
            proposed = optimal_mask(p, q, delta)
            best = gain(masks @ p, masks @ q, delta).max()
            worst = max(worst, abs(best - gain(p[proposed].sum(), q[proposed].sum(), delta)))
    if worst > 1e-12:
        raise ValueError("Fixed positive tilt failed exhaustive verification")
    return worst


@dataclass
class Partition:
    p: np.ndarray
    q: np.ndarray
    representatives: np.ndarray
    shallow_log_probs: np.ndarray
    label_cell: int
    base_kl: float
    base_nll: float

    def evaluate(self, mask, delta):
        p_in, q_in = self.p[mask].sum(), self.q[mask].sum()
        norm = np.log1p(np.expm1(delta) * p_in)
        scores = self.shallow_log_probs + delta * mask
        top = self.representatives[scores == scores.max()].min()
        return dict(kl=self.base_kl + norm - delta*q_in,
                    nll=self.base_nll + norm - delta*mask[self.label_cell],
                    top=int(top), p_in=p_in, q_in=q_in)


def partition(ids, rank, label, lp, p, q, base):
    if ids is None:
        return Partition(p, q, np.arange(len(p)), lp, label, base["kl"], base["nll"])
    tail = np.ones(len(p), dtype=bool)
    tail[ids] = False
    first_other = rank[np.argmax(tail[rank])]
    representatives = np.append(ids, first_other)
    label_pos = np.flatnonzero(ids == label)
    label_cell = int(label_pos[0]) if len(label_pos) else len(ids)
    return Partition(np.append(p[ids], p[tail].sum()), np.append(q[ids], q[tail].sum()),
                     representatives, lp[representatives], label_cell, base["kl"], base["nll"])


def calibrate(cases, vocab_size):
    rank = np.sum([x.q for x in cases], axis=0) / np.sum([x.p for x in cases], axis=0)
    expected = np.ones(vocab_size)
    observed = np.ones(vocab_size)
    for case in cases:
        ids = case.representatives[:-1]
        expected[ids] += case.p[:-1] * rank[:-1]
        observed[ids] += case.q[:-1]
    return rank, observed / expected


def summarize_prices(rows, quant, source, domains):
    report = {}
    base = quant["prices"]["q4_4"]
    for domain in domains:
        old = quant["domains"][domain]["metrics"]
        names = [n for n in old if "oracle" not in n and not n.startswith("ideal")]
        frontier = sorted((quant["prices"][n], old[n]["kl"]) for n in names)
        metrics = summarize(rows, domain, source["teacher_top"])
        for values in metrics.values():
            cost = min_cost(values["kl"], frontier)
            values.update(free_ratio=cost/base, paid_ratio=cost/(base+EXTRA_BYTES),
                          extra_bytes_at_1_15=cost/1.15-base)
        min_size = {}
        target = {}
        for key, extra in (("free_ratio", 0), ("paid_ratio", EXTRA_BYTES)):
            min_size[key] = next((k for k in SIZES if metrics[f"top{k}"][key] >= 1.15), None)
            target[key] = at_budget(1.15*(base+extra), names, quant["prices"], old)[0]
        report[domain] = dict(metrics=metrics, minimum_tested_shortlist=min_size,
                              threshold_kl_for_1_15=target)
    return report


def main(args):
    start = perf_counter()
    exhaustive_error = check_exhaustive()
    cap = read(args.capture)
    quant = json.loads(args.quant_report.read_text())
    source = np.load(args.metrics, allow_pickle=False)
    previous = np.load(args.tilts, allow_pickle=False)
    for path in (args.capture, args.metrics, args.tilts):
        if quant["hashes"][str(path)] != digest(path):
            raise ValueError(f"Source evidence changed: {path}")
    deltas = {d: -v["ideal"] for d, v in quant["fitted_on_other_domain"].items()}
    labels = source["target"]
    results = {}
    shortlists = []
    direct_error = 0.
    seen_docs = set()
    for j, (key, r4, r8, _, _) in enumerate(vocab_rows(cap[1:-1], args.scratch, args.teachers)):
        domain, doc, pos = key
        if key != (source["domain"][j], source["document"][j], source["position"][j]):
            raise ValueError("Different held position")
        lp, lq = logprob(r4), logprob(r8)
        p, q = np.exp(lp), np.exp(lq)
        label, delta = int(labels[j]), deltas[domain]
        base = raw_metrics(lp, lq, q, label)
        rank = np.argsort(-r4, kind="stable")
        rng = np.random.default_rng(187000+j)
        random_ids = rng.choice(len(p), size=32, replace=False)
        partitions = [(f"top{k}", rank[:k]) for k in SIZES] + [("random32", random_ids), ("full", None)]
        for name, ids in partitions:
            case = partition(ids, rank, label, lp, p, q, base)
            mask = optimal_mask(case.p, case.q, delta)
            result = case.evaluate(mask, delta)
            results.setdefault(name, []).append(result)
            if name == "top32":
                shortlists.append(case)
            if (domain, doc) not in seen_docs:
                if ids is None:
                    words = mask
                else:
                    words = np.full(len(r4), mask[-1], dtype=bool)
                    words[ids] = mask[:-1]
                direct = raw_metrics(logprob(r4 + delta*words), lq, q, label)
                direct_error = max(direct_error, abs(direct["kl"]-result["kl"]),
                                   abs(direct["nll"]-result["nll"]))
                if direct["top"] != result["top"]:
                    raise ValueError("Tail representative did not reproduce full-vocabulary argmax")
        seen_docs.add((domain, doc))
    if len(shortlists) != len(labels) or direct_error > 1e-9:
        raise ValueError("Missing prefix or incorrect full-vocabulary check")
    learn = {d: calibrate([x for x, other in zip(shortlists, source["domain"], strict=True)
                           if d != other], len(r4)) for d in deltas}
    for case, domain in zip(shortlists, source["domain"], strict=True):
        rank_ratio, words = learn[domain]
        for name in ("rank32", "word_rank32"):
            pseudo = case.p * rank_ratio
            if name == "word_rank32":
                pseudo[:-1] *= words[case.representatives[:-1]]
            pseudo /= pseudo.sum()
            mask = optimal_mask(case.p, pseudo, deltas[domain])
            results.setdefault(name, []).append(case.evaluate(mask, deltas[domain]))
    rows = {k: source[k] for k in ("domain", "document", "position", "teacher_top", "target")}
    for name, records in results.items():
        for key in ("kl", "nll", "top", "p_in", "q_in"):
            rows[f"{name}__{key}"] = np.array([r[key] for r in records])
    family = np.stack([rows[f"top{k}__kl"] for k in SIZES] + [rows["full__kl"]])
    violation = max(np.diff(family, axis=0).max(),
                    (rows["full__kl"] - previous["ideal_constant__kl"]).max(),
                    (previous["ideal_oracle__kl"] - rows["full__kl"]).max())
    if violation > 1e-9:
        raise ValueError("Nested shortlist or fixed/free amplitude bound failed")
    report = summarize_prices(rows, quant, source, deltas)
    with args.rows.open("xb") as target:
        np.savez_compressed(target, **rows)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak > 2**30 or args.rows.stat().st_size > 2**21:
        raise MemoryError("Registered memory or artifact limit exceeded")
    paths = (args.protocol, args.capture, args.metrics, args.tilts, args.quant_report,
             args.rows, Path(__file__))
    print(json.dumps(dict(revision=quant["revision"], domains=report, fixed_boost=deltas,
        extra_bytes=EXTRA_BYTES, exhaustive_cases=54, exhaustive_error=exhaustive_error,
        direct_error=direct_error, direct_documents=len(seen_docs), inequality_violation=violation,
        seconds=perf_counter()-start, peak_bytes=peak, hashes={str(p):digest(p) for p in paths}),
        indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "metrics", "tilts", "quant_report", "scratch", "teachers", "protocol", "rows"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
