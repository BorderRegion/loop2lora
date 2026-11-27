"""Bound productive throughput for measured, serially dispatched stage implementations."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def prices(records, length):
    groups = {}
    for r in records:
        if r["kind"] != "price" or r["length"] != length:
            continue
        for mode, samples in r["event_host_ms"].items():
            if len(samples) < 20:
                raise ValueError("formal stage prices need at least 20 repetitions")
            if r[f"{mode}_output_diff"] != 0 or r[f"{mode}_kv_diff"] != 0:
                continue
            groups.setdefault(r["stage"], []).append(dict(
                w=r["logical_w"], q=r["positions_per_kv"], physical=r["physical_w"],
                policy=r["policy"], mode=mode, ms=median(s[1] for s in samples)))
    return groups


def cdb_cost(options, distinct):
    # A continuously ready cohort can issue documented groups in sequence.
    best_by_width = {}
    for row in options:
        if row["q"] == 1:
            w = row["w"]
            best_by_width[w] = min(best_by_width.get(w, math.inf), row["ms"])
    @lru_cache(None)
    def run(count):
        if not count:
            return 0.0
        return min(cost + run(count-w) for w, cost in best_by_width.items() if w <= count)
    return run(distinct) / distinct


def oracle_unit(options, active):
    # Even a clairvoyant scheduler cannot turn a single invocation into more
    # productive target positions than its measured width or its live positions.
    row = min(options, key=lambda r: r["ms"]/min(active, r["w"]))
    return dict(ms_per_target=row["ms"]/min(active, row["w"]), batch=row)


def estimate(groups, counts):
    if any(name not in groups or not any(r["w"] == 1 for r in groups[name]) for name in counts):
        raise ValueError("missing a singleton light or heavy stage")
    estimates = []
    for b in (1, 2, 4, 8, 16, 32):
        ordinary = {name: cdb_cost(groups[name], b) for name in counts}
        baseline = sum(n*ordinary[name] for name, n in counts.items())
        for ahead in (4, None):
            active = b*(ahead+1) if ahead is not None else math.inf
            quote = {name: oracle_unit(groups[name], active) for name in counts}
            lower = sum(n*quote[name]["ms_per_target"] for name,n in counts.items())
            ratio = baseline/lower
            if ratio < 1-1e-9:
                raise ValueError("optimistic target service excludes a CDB execution")
            estimates.append(dict(concurrent_requests=b, max_tentative_per_request=ahead,
                                  cdb_ms_per_committed_position=baseline, cdb_per_stage=ordinary,
                                  oracle_min_ms_per_committed_position=lower, oracle_per_stage=quote,
                                  max_productive_throughput_ratio_in_price_model=ratio,
                                  ratio_with_cdb_5pct_slower_and_oracle_5pct_faster=ratio*1.05/0.95))
    return estimates


def main(args):
    result = []
    for path in args.curves:
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        setup = rows[0]
        if setup["kind"] != "setup" or rows[-1]["kind"] != "complete":
            raise ValueError(f"incomplete curve file {path}")
        counts = {"core": setup["depth"]}
        if setup["model"] == "huginn":
            counts.update(prelude=1, coda=1)
        else:
            counts["head"] = 1
        for length in setup["lengths"]:
            groups = prices(rows, length)
            result.append(dict(model=setup["model"], depth=setup["depth"], length=length,
                               source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               charges_per_position=counts, rows=estimate(groups, counts)))
    with args.output.open("x") as out:
        json.dump(dict(scope="fully busy closed cohort, additive serial measured stage host medians, productive throughput",
                       eligibility="whole stage output and new KV match the native fixture in that measured mode",
                       oracle="free drafts, correct identities, no rejection, independently best layout and width per stage",
                       omissions="no arrival, queue, prefill, delivery, EOS, allocator, extra verification or unmeasured kernel",
                       measurements=result), out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("curves", nargs="+", type=Path)
    main(parser.parse_args())
