"""Paired article bootstrap for teacher KL and next-token NLL (standard library)."""

import argparse
import json
import random
import statistics
from pathlib import Path


def quantile(xs, frac):
    xs = sorted(xs)
    p = frac * (len(xs) - 1)
    i = int(p)
    return xs[i] + (p - i) * (xs[min(i + 1, len(xs) - 1)] - xs[i])


def report(path, reference, corpus=None):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("unfinished measurement")
    arms = {}
    for row in rows:
        if row["kind"] == "article" and (corpus is None or row.get("corpus") == corpus):
            group = arms.setdefault(row["arm"], {})
            if row["i"] in group:
                raise ValueError("duplicate article")
            group[row["i"]] = row
    paired = sorted(arms[reference])
    rng = random.Random(261126)
    draws = [[rng.choice(paired) for _ in paired] for _ in range(2000)]
    result = {}
    for name, group in arms.items():
        if sorted(group) != paired:
            raise ValueError("unpaired article panel")
        vals = {k: statistics.mean(r[k] for r in group.values()) for k in ("nll", "kl", "top1")}
        for k in ("nll", "kl"):
            differences = {i: group[i][k] - arms[reference][i][k] for i in paired}
            boot = [sum(differences[i] for i in samp) / len(samp) for samp in draws]
            vals[k + "_diff_interval"] = [quantile(boot, p) for p in (.025, .975)]
        if "mse" in group[paired[0]]:
            vals["relative_mse"] = sum(r["mse"] for r in group.values()) / sum(
                r["displacement_energy"] for r in group.values())
        result[name] = vals
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--reference", default="skip")
    p.add_argument("--corpus", help="select one held-out corpus for paired resampling")
    args = p.parse_args()
    print(json.dumps(report(args.raw, args.reference, args.corpus), indent=2, allow_nan=False))
