"""Recompute E126 performance and fidelity from the event and request samples."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

from logit_direction import digest, read


def report(micro, request, warmed):
    m = read(micro)
    if m[-1]["kind"] != "complete" or not m[-1]["passed"]:
        raise ValueError("missing microbenchmark gate")
    medians = {}
    for r in (v for v in m if v["kind"] == "timing"):
        medians[r["family"]] = {k: median(s) for k, s in r["device_ms"].items()}
        if medians[r["family"]] != r["medians"] or any(len(z) != 24 for z in r["device_ms"].values()):
            raise ValueError("timing medians differ")
    numeric = {method: max(r["relative_rms"] for r in m if r["kind"] == "numeric" and r["method"] == method)
               for method in ("split", "online", "sdpa") if any(r.get("method") == method and r["kind"] == "numeric" for r in m)}
    results = {}
    for path in (request, warmed):
        rows = read(path)
        if rows[-1]["kind"] != "complete" or rows[0]["micro_sha256"] != digest(micro):
            raise ValueError("book evaluation or micro results differ")
        timed = [v for v in rows if v["kind"] == "timing"]
        labels = [v["method"] for v in timed]
        if labels != labels[::-1] or not all(len(v["step_s"]) == 24 for v in timed):
            raise ValueError("unbalanced warm timing")
        times = {label: 1000 * sum(v["seconds"] for v in timed if v["method"] == label) / 48 for label in set(labels)}
        paired = next(v for v in rows if v["kind"] == "conditional")
        quality = {}
        for label, v in paired["vs_native"].items():
            if (not isclose(times[label], paired["ms_per_token"][label]) or len(v["kl"]) != 24
                    or sum(v["matches"]) != v["top_matches"]):
                raise ValueError("per-token evidence differs")
            quality[label] = dict(agreement=sum(v["matches"]), max_kl=max(v["kl"]), mean_kl=mean(v["kl"]),
                                  mean_nll_excess=mean(v["nll_excess"]))
        control = paired["control"]
        speeds = {label: times[control] / time for label, time in times.items()}
        if not isclose(speeds["stream"], paired["speed"]):
            raise ValueError("paired speed differs")
        results[path.stem] = dict(ms_per_token=times, speed=speeds, vs_native=quality,
                                  free_runs=sum(v["kind"] == "free" for v in rows), process_s=rows[-1]["seconds"])
    return dict(inputs_sha256={p.name: digest(p) for p in (micro, request, warmed)}, micro_ms=medians,
                micro_max_relative_rms=numeric, micro_check=m[-1], books=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("micro", "request", "warmed"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.micro, a.request, a.warmed), indent=2, allow_nan=False, sort_keys=True))
