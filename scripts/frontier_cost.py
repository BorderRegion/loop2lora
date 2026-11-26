"""Pair quality with streamed weight bytes and the two-depth, zero-extra-cost latency model."""

import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(raw, timing, geometry):
    rows = [json.loads(l) for l in raw.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("unfinished frontier")
    timing = json.loads(timing.read_text())
    setup = json.loads(geometry.read_text().splitlines()[0])
    count, groups = setup["weights"], setup["nscales_per_bank"]
    full = timing["core_matrix_bytes"]
    inj = full - 2*count

    def megabytes(name):
        prefix, depth = name.split("_")
        n = int(depth)
        if prefix == "bf16":
            return n*full/1e6
        if prefix.startswith("delta"):
            low = int(prefix[-1])
            codes = 5*4 + (n-5)*low
        else:
            codes = int(prefix[1:])*n
        return (n*inj + count*codes/8 + n*groups*2)/1e6

    result = {}
    for corpus in sorted({r["corpus"] for r in rows if r["kind"] == "article"}):
        panel = [r for r in rows if r.get("corpus") == corpus]
        values = {a: dict(kl=mean(r["kl"] for r in panel if r["arm"] == a),
                          nll=mean(r["nll"] for r in panel if r["arm"] == a),
                          weight_MB=megabytes(a))
                  for a in sorted({r["arm"] for r in panel})}
        comparisons = {}
        for a in [a for a in values if a.startswith("delta")]:
            matched = [b for b in values if not b.startswith("delta") and values[b]["kl"] <= values[a]["kl"]]
            baseline = min(matched, key=megabytes)
            speeds = {}
            for length, line in timing["lengths"].items():
                def predicted_ms(arm):
                    return line["estimated_fixed_ms"] + line["estimated_ms_per_round"]*megabytes(arm)*1e6/full
                speeds[length] = predicted_ms(baseline)/predicted_ms(a)
            comparisons[a] = dict(baseline=baseline, zero_overhead_relative_speed=speeds)
        result[corpus] = dict(arms=values, comparisons=comparisons)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "timing", "geometry"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.raw, args.timing, args.geometry), indent=2, allow_nan=False))
