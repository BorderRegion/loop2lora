"""Audit and price full-vocabulary readouts after causal transport across tokens."""

import argparse
import json
from pathlib import Path

import numpy as np

from coda_margin_dynamics import DOMAINS, common_policy, metrics
from completion_frontier import baseline_curve
from logit_direction import digest, read
from source_additivity import affordable_kl, min_cost


def summarize(args):
    raw = read(args.raw)
    ref = read(args.reference)
    old = json.loads(args.costs.read_text())
    docs = [r for r in raw if r["kind"] == "document"]
    panel = {r["index"]: r for r in ref if r["kind"] == "document"}
    setup = raw[0]
    if (raw[-1]["kind"] != "complete" or [r["index"] for r in docs] != list(range(16, 32))
            or setup["reference_sha256"] != digest(args.reference) or setup["protocol_sha256"] != digest(args.protocol)
            or setup["script_sha256"] != digest(args.capture) or raw[1]["weights_sha256"] != digest(args.weights)
            or old["hashes"]["raw"] != digest(args.reference) or setup["revision"] != old["revision"]
            or raw[1]["training_documents"] != [panel[i]["token_sha256"] for i in range(16)]):
        raise ValueError("capture no longer matches inputs")
    for row in docs:
        refrow = panel[row["index"]]
        if any(row[k] != refrow[k] for k in ("i", "corpus", "token_sha256", "seed")):
            raise ValueError("different evaluation documents")
        for name in ("late4", "native8"):
            for k in ("kl", "nll", "chosen"):
                if not np.allclose(row["metrics"][name][k], refrow["native"][name][k], rtol=0, atol=2e-5):
                    raise ValueError("reference mismatch")
    ordinary = [f"{family}{n}" for family in ("native", "late") for n in range(4, 9)]
    ordinary += ["cal5", "native_odds", "late_odds"]
    prices = {n: old["prices"][n] for n in ordinary}
    with np.load(args.weights, allow_pickle=False) as ws:
        parameter_bytes = sum(ws[k].nbytes for k in ws.files if k.startswith("own_"))
        head_bytes = ws["heads"].nbytes
    fields = list(docs[0]["metrics"])
    tested = [name for name in fields if name not in ("late4", "native8")]
    for name in tested:
        prices[name] = prices["late4"] + (0 if name == "previous8" else parameter_bytes)
        if name in ("heads", "reverse"):
            prices[name] += head_bytes
    stats, geometry, intervals, curves, economics = {}, {}, {}, {}, {}
    for domain in DOMAINS:
        rows = [r for r in docs if r["corpus"] == domain]
        if len(rows) != 8:
            raise ValueError("domain size changed")
        truth = np.concatenate([panel[r["index"]]["native"]["native8"]["chosen"] for r in rows])
        stats[domain] = {n: old["domains"][domain][n] for n in ordinary}
        for name in tested:
            vectors = {k: np.concatenate([r["metrics"][name][k] for r in rows]) for k in ("kl", "nll", "chosen")}
            stats[domain][name] = metrics(vectors, truth)
        for name in ("late4", "native8"):
            for k in ("kl", "nll"):
                if abs(np.mean([r["metrics"][name][k] for r in rows]) - stats[domain][name][k]) > 2e-5:
                    raise ValueError("aggregate mismatch")
        fractions = np.array([r["checks"]["projection_fraction"] for r in rows])
        errs = {n: float(np.mean([r["checks"]["relative_squared_error"][n] for r in rows])) for n in fields}
        if abs(errs["projection"] + fractions.mean() - 1) > .001:
            raise ValueError("stored and computed projection energies disagree")
        geometry[domain] = dict(mean_relative_mse=errs, fraction=float(fractions.mean()),
                                last16_fraction=float(fractions[:, -16:].mean()),
                                normal=max(r["checks"]["projection_normal"] for r in rows))
        rng = np.random.default_rng(166001)
        samples = rng.integers(0, len(rows), (4096, len(rows)))
        intervals[domain] = {}
        for name in tested:
            intervals[domain][name] = {}
            for control in ("own", "reverse", "previous8", "late4"):
                diff = np.array([np.mean(r["metrics"][control]["kl"]) - np.mean(r["metrics"][name]["kl"]) for r in rows])
                lo, hi = np.quantile(diff[samples].mean(1), (.025, .975))
                intervals[domain][name][control] = [float(diff.mean()), float(lo), float(hi)]
        curves[domain] = baseline_curve({n: stats[domain][n]["kl"] for n in ordinary},
                                        {n: prices[n] / 1e9 for n in ordinary})
        economics[domain] = {
            n: dict(equal_kl_ratio=min_cost(stats[domain][n]["kl"], curves[domain]) * 1e9 / prices[n],
                    required_kl_at_115=affordable_kl(1.15 * prices[n] / 1e9, curves[domain])) for n in tested}
    matched = {n: common_policy(stats, prices, ordinary, n) for n in tested}
    relative = {n: common_policy(stats, prices, ordinary + ["own", "uniform", "previous8", "reverse"], n)
                for n in ("heads", "kernel", "projection")}
    return dict(revision=setup["revision"], wiki_revision=setup["wiki_revision"], hashes={
        name: digest(getattr(args, name)) for name in ("raw", "reference", "costs", "protocol", "capture", "weights")},
        capture_seconds=raw[-1]["seconds"], coefs_bytes=parameter_bytes, head_coefs_bytes=head_bytes,
        dense_bytes=prices, additional_history_bytes=dict(bf16_one_row=2*5280, max_63row_read=63*2*5280,
            mean_read_if_dense=31.5*2*5280, kernel_also_needs_shallow_addresses=True),
        domains=stats, geometry=geometry, kl_reduction_document_bootstrap=intervals,
        ordinary_curve_GB=curves, matched_kl=economics, common_six_metrics=matched,
        common_with_history_controls=relative)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "weights", "reference", "costs", "protocol", "capture"):
        p.add_argument(field, type=Path)
    print(json.dumps(summarize(p.parse_args()), allow_nan=False, separators=(",", ":")))
