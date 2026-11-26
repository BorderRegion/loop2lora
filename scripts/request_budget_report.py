"""Recompute the Amdahl limits and equivalent decode work for a cold long prompt."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from core_depth_report import read


def budget(prefill, directory, decode, count):
    common = prefill + directory
    total = common + decode
    goal = 1.3
    remaining_decode = total / goal - common
    remaining_prefill = total / goal - directory - decode
    return dict(
        total_s=total, prefill_fraction=prefill/total,
        speed_when_decode_free=total/common, speed_when_decode_and_directory_free=total/prefill,
        speed_when_decode_halved=total/(common + decode/2),
        speed_when_prefill_halved=total/(prefill/2 + directory + decode),
        max_decode_s_at_1_3=remaining_decode if remaining_decode > 0 else None,
        needed_decode_ratio_at_1_3=decode/remaining_decode if remaining_decode > 0 else None,
        max_prefill_s_at_1_3=remaining_prefill if remaining_prefill > 0 else None,
        needed_prefill_ratio_at_1_3=prefill/remaining_prefill if remaining_prefill > 0 else None,
        post_first_tokens_for_1_3_with_half_decode=math.ceil((goal-1)*common/(decode/count*(1-goal/2)))
        if count and decode else None)


def report(raw, wide, shape):
    run, old = read(raw), read(wide)
    with shape.open() as f:
        geometry = json.loads(f.readline())
    if len({r["revision"] for r in (run[0],old[0],geometry)}) != 1:
        raise ValueError("different model")
    check = next(r for r in run if r["kind"] == "check")
    if "kl" in check and check["eligible"] != (check["kl"] <= .005 and check["top_agreement"] >= .90):
        raise ValueError("wrong backend selection")
    docs = {r["name"]:r for r in old if r["kind"] == "document"}
    books = {}
    for row in (r for r in run if r["kind"] == "document"):
        doc = docs[row["name"]]
        if row["token_sha256"] != doc["token_sha256"] or row["char_offset"] != doc["char_offset"]:
            raise ValueError("different prompt")
        if row["backend"] != ("musa_flash" if check["eligible"] else "blocked"):
            raise ValueError("incorrect prefill backend")
        n = len(row["output"]) - 1
        if n != len(row["latency_ms"]) or (n != 63 and not row["stops_at_eos"]):
            raise ValueError("missing greedy outputs")
        p, index, d = row["prefill_s"], row["directory_s"], row["decode_s"]
        if abs(row["total_s"] - (p+index+d)) > 1e-5 or abs(d-sum(row["latency_ms"])/1000) > .05:
            raise ValueError("whole-request timing mismatch")
        observed = budget(p, index, d, n)
        steady = None
        if n > 7:
            ms = median(row["latency_ms"][7:])
            steady = dict(median_decode_ms=ms, **budget(p,index,n*ms/1000,n))
        books[row["name"]] = dict(prefill_s=p, directory_s=index, decode_s=d, generated=n+1,
                                  first_decode_ms=row["latency_ms"][0] if n else None, measured=observed,
                                  steady=steady, peak_gib=row["peak_bytes"]/2**30)
    if books:
        first = next(iter(books.values()))
        stop = first["measured"]["total_s"] > 75 or not check["eligible"] or first["measured"]["speed_when_decode_free"] < 1.15
        if len(books) != (1 if stop else 2):
            raise ValueError("incorrect replication gate")
    elif check["seconds"] <= 30:
        raise ValueError("no request measured despite valid initial budget")
    if run[-1]["seconds"] > 190:
        raise ValueError("budget exceeded")

    length, layers = run[0]["prefix"], 24
    d, ff = geometry["d"], geometry["ffn"]
    # One multiplication and one addition per multiply-accumulate. Attention counts
    # QK and the weighted V sum over the causal triangle, projections include all rows.
    projections = layers*length*(8*d*d + 6*d*ff)
    attention = 2*layers*d*length*(length+1)
    full = 4*(projections + attention)
    arithmetic = dict(four_loop_flops=full, projections_per_loop=projections, causal_attention_per_loop=attention,
                      causal_attention_fraction=attention/(projections+attention),
                      ideal_ratio_if_three_attention_free=full/(4*projections + attention))
    return dict(revision=run[0]["revision"], short_check=check, books=books,
                prefill_arithmetic=arithmetic, seconds=run[-1]["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","wide","shape"):
        parser.add_argument(name,type=Path)
    print(json.dumps(report(**vars(parser.parse_args())),indent=2))
