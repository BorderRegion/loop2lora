"""Bound cross-request shallow prefix reuse on the frozen offered windows, in position-visits."""

import argparse
import hashlib
import json
from pathlib import Path


def overlaps(earlier, query):
    best = 0
    source = None
    extendible = 0
    for row, prefix in earlier:
        length = next((i for i, (a, b) in enumerate(zip(prefix, query)) if a != b),
                      min(len(prefix), len(query)))
        if length > best:
            best, source = length, row
        if length == len(prefix) < len(query):
            extendible += 1
    return best, source, extendible


def measure(rows, tokens, model, shallow, deep):
    earlier = {shallow: [], deep: []}
    witnesses = []
    total_work = 0
    for row in rows:
        rid = row["row"]
        depth = row[model + "_depth"]
        ids = tokens[str(rid)][model]
        if len(ids) != row["models"][model]["tokens"]:
            raise ValueError("inconsistent tokenized input")
        total_work += len(ids) * depth
        if depth == deep:
            low, low_source, low_ext = overlaps(earlier[shallow], ids)
            high, high_source, high_ext = overlaps(earlier[deep], ids)
            witnesses.append(dict(row=rid, shallow_prefix=low, shallow_row=low_source,
                                  deep_prefix=high, deep_row=high_source,
                                  earlier_extendible_prompts=low_ext + high_ext))
        earlier[depth].append((rid, ids))
    reusable = sum(r["shallow_prefix"] for r in witnesses)
    incremental = sum(max(0, r["shallow_prefix"] - r["deep_prefix"]) for r in witnesses)
    return dict(quarter=rows[0]["quarter"], split=rows[0]["split"], offered=len(rows),
                deep_offers=len(witnesses), all_prefill_visits=total_work,
                shallow_reusable_visits=shallow * reusable,
                extra_shallow_visits_beyond_full_depth_cache=shallow * incremental,
                deep_visits_to_upgrade_these_extra_positions=(deep - shallow) * incremental,
                max_shallow_prefix=max((r["shallow_prefix"] for r in witnesses), default=0),
                earlier_extendible_prompts=sum(r["earlier_extendible_prompts"] for r in witnesses),
                deep_requests=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "tokens", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    token_data = args.tokens.read_bytes()
    token_hash = hashlib.sha256(token_data).hexdigest()
    if token_hash != manifest["token_cache_sha256"]:
        raise ValueError("different prompt tokenizations")
    tokens = json.loads(token_data)
    result = {}
    for model, shallow, deep in (("ouro", 4, 8), ("huginn", 16, 32)):
        result[model] = []
        for q in range(4):
            rows = [r for r in manifest["requests"] if r["quarter"] == q]
            clock = [r["arrival_100ns"] for r in rows]
            if len(set(clock)) != 48 or clock != sorted(clock):
                raise ValueError("expected a complete window with ordered, distinct arrivals")
            result[model].append(measure(rows, tokens, model, shallow, deep))
    report = dict(scope="All earlier offered input prefixes in the same window are free, resident and "
                        "numerically interchangeable. Counts are input position-visits only. An earlier "
                        "whole prompt strictly inside a later prompt could extend via generated output "
                        "and is reported separately. No within-request speculation or latency bound.",
                  manifest_sha256=hashlib.sha256(raw).hexdigest(), token_cache_sha256=token_hash,
                  models=result)
    with args.output.open("x") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
