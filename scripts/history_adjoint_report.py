"""Price the measured quality of teacher-chosen perturbations of equal length."""

import argparse
import json
from pathlib import Path

import numpy as np

from coda_margin_dynamics import DOMAINS, common_policy, metrics
from logit_direction import digest, read
from source_additivity import min_cost


def run(args):
    raw = read(args.raw)
    base = json.loads(args.transport.read_text())
    ref = read(args.reference)
    docs = [r for r in raw if r["kind"] == "document"]
    earlier = {r["index"]: r for r in ref if r["kind"] == "document"}
    if (raw[-1]["kind"] != "complete" or [r["index"] for r in docs] != list(range(16, 32))
            or raw[0]["weights_sha256"] != base["hashes"]["weights"]
            or raw[0]["previous_sha256"] != base["hashes"]["raw"]
            or raw[0]["reference_sha256"] != digest(args.reference)
            or raw[0]["script_sha256"] != digest(args.capture) or raw[0]["protocol_sha256"] != digest(args.protocol)):
        raise ValueError("input mismatch")
    endpoint = ("past", "sign", "outside", "full")
    modes = [*endpoint, "euclidean", "complement_only"]
    ordinary = [n for n in base["dense_bytes"] if n.startswith(("native", "late"))] + ["cal5"]
    prices = base["dense_bytes"].copy()
    prices.update({n: prices["own"] for n in modes})
    stats = {d: dict(base["domains"][d]) for d in DOMAINS}
    economic, sensitivity, selected, spans, intervals = {}, {}, {}, {}, {}
    for domain in DOMAINS:
        rows = [r for r in docs if r["corpus"] == domain]
        targets = [earlier[r["index"]]["native"]["native8"]["chosen"] for r in rows]
        teacher = np.concatenate(targets)
        if len(rows) != 8 or any(r["token_sha256"] != earlier[r["index"]]["token_sha256"] for r in rows):
            raise ValueError("held set changed")
        sensitivity[domain] = {}
        for tag in ("past", "sign", "outside"):
            a = np.array([r["geometry"][tag] for r in rows])
            sensitivity[domain][tag] = dict(mean=float(a.mean()), median=float(np.median(a)), last16=float(a[:, -16:].mean()))
        spans[domain] = dict(max_pythagoras=max(r["geometry"]["pythagoras"] for r in rows),
                             max_normal=max(r["geometry"]["normal"] for r in rows),
                             row_checks=[r["gradient_check"] for r in rows if r["gradient_check"]])
        selected[domain], economic[domain] = {}, {}
        article_kl = {}
        for mode in modes:
            names = ["own", *(mode+"_"+str(x) for x in (.25, .5, 1.))] if mode in endpoint else [mode]
            table = {k: np.array([[r["quality"][n][k] for n in names] for r in rows])
                     for k in ("kl", "nll", "chosen")}
            idx = table["kl"].argmin(axis=1)
            selected[domain][mode] = np.bincount(idx.ravel(), minlength=len(names)).tolist()
            values = {k: np.take_along_axis(a, idx[:, None, :], axis=1).reshape(8, 64) for k, a in table.items()}
            article_kl[mode] = values["kl"].mean(axis=1)
            stats[domain][mode] = metrics({k: v.ravel() for k, v in values.items()}, teacher)
            economic[domain][mode] = min_cost(stats[domain][mode]["kl"], base["ordinary_curve_GB"][domain])*1e9 / prices[mode]
        rng = np.random.default_rng(167010)
        boot = rng.integers(0, 8, (4096, 8))
        intervals[domain] = {}
        for control in ("sign", "outside", "euclidean"):
            diff = article_kl[control]-article_kl["past"]
            q = np.quantile(diff[boot].mean(1), [.025, .975])
            intervals[domain][control] = [float(diff.mean()), *q.tolist()]
    common = {name: common_policy(stats, prices, ordinary, name) for name in modes}
    return dict(revision=raw[0]["revision"], wiki_revision=raw[0]["wiki_revision"], hashes={
        n: digest(getattr(args, n)) for n in ("raw", "transport", "reference", "protocol", "capture")},
        capture_seconds=raw[-1]["seconds"], audit_E166=raw[1], prices=prices, domains=stats,
        sensitivity_fraction=sensitivity, projections=spans, best_scale_counts=selected,
        equal_kl_ratios=economic, common_six_metrics=common, paired_KL_reduction_of_past=intervals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "transport", "reference", "protocol", "capture"):
        p.add_argument(field, type=Path)
    print(json.dumps(run(p.parse_args()), separators=(",", ":"), allow_nan=False))
