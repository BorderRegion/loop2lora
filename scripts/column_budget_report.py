"""Price the two single-stream timings against the recorded-projection replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(args):
    packed, budget = load(args.packed), load(args.budget)
    quality = json.loads(args.quality.read_text())
    if (packed[-1]["kind"] != "complete" or budget[-1]["kind"] != "complete"
            or budget[0]["previous_sha256"] != digest(args.packed)
            or packed[0]["revision"] != budget[0]["revision"] or packed[0]["revision"] != quality["revision"]):
        raise ValueError("incompatible or incomplete runs")
    for data in (packed, budget):
        if any(len(r["greedy_ms"]) != 6 or len(r["forced_ms"]) != 3 for r in data if r["kind"]=="decode"):
            raise ValueError("incomplete decode")
    if sum(r["kind"] == "verified" and r["exact"] for r in budget) != 2:
        raise ValueError("oracle replay mismatch")
    size = next(r["sizes"] for r in packed if r["kind"] == "prepared")
    dynamic_bytes = 16*(size["high"]+size["scales"]) + size["low"] + 15*(size["low"]//4+size["norm"])
    micro = [r for r in packed if r["kind"]=="micro"]
    micro_totals = {k:sum(median(r["milliseconds"][k]) for r in micro) for k in micro[0]["milliseconds"]}
    by_domain = {}
    for domain in quality["domains"]:
        measurements = {r["arm"]: {t:mean(r[t]) for t in ("greedy_ms","forced_ms")} for r in packed + budget
                        if r["kind"]=="decode" and r["corpus"]==domain}
        targets = {}
        for measure in ("greedy_ms","forced_ms"):
            t = {a:s[measure] for a,s in measurements.items()}
            target = t["bf16_12"]/1.15
            remaining = target - t["replay_16"]
            floor = t["replay_16"] + dynamic_bytes/(768e6)
            targets[measure] = dict(target_ms=target, projection_budget_ms=remaining,
                required_effective_GBs=dynamic_bytes/(remaining*1e6) if remaining>0 else None,
                serialized_time_at_nameplate_ms=floor, serialized_ratio_at_nameplate=t["bf16_12"]/floor,
                measured_candidate_over_native12=t["event25_16"]/t["bf16_12"])
        by_domain[domain] = dict(timings=measurements, projection_budget=targets,
                                 kl={k:quality["domains"][domain][k]["kl"] for k in ("bf16_10","bf16_12","q4_16","event25_16")})
    print(json.dumps(dict(hashes={k:digest(getattr(args,k)) for k in ("packed","budget","quality")},
                          packed_projection_bytes_per_token=dynamic_bytes,
                          device_spec="https://docs.mthreads.com/s4000/s4000-doc-online/product_specifications/",
                          advertised_GBs=768, micro_sum_ms=micro_totals, domains=by_domain),indent=2,allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("packed","budget","quality"):
        p.add_argument(arg,type=Path)
    main(p.parse_args())
