"""Audit retained rows and compare paid selectors against both change baselines."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(path, reference):
    raw, prior = read(path), read(reference)
    setup = raw[0]
    if setup["revision"] != prior[0]["revision"] or setup["prefix"] != prior[0]["prefix"]:
        raise ValueError("model or prefix mismatch")
    n = setup["prefix"]
    old = {(r["i"],r["arm"]):r for r in prior if r["kind"] == "arm"}
    books = {}
    for doc in (r for r in raw if r["kind"] == "document"):
        i = doc["i"]
        rows = {r["arm"]:r for r in raw if r["kind"] == "arm" and r["i"] == i}
        if list(rows) != doc["order"]:
            raise ValueError("incomplete comparison")
        out, sets = {}, {}
        for arm, row in rows.items():
            metric = {k:row[k] for k in ("kl","nll_excess","total_s","build_s","first_s","directory_s",
                                          "decode_s","cache_bytes","peak_bytes")}
            native = rows["native"]
            if len(row["token_kl"]) != 64 or abs(row["kl"]-mean(row["token_kl"][1:])) > 1e-7:
                raise ValueError("incorrect KL aggregation")
            excess = mean(x-y for x,y in zip(row["nll"][1:], native["nll"][1:], strict=True))
            if abs(excess-row["nll_excess"]) > 1e-6:
                raise ValueError("incorrect NLL aggregation")
            metric.update(top_match_63=sum(x==y for x,y in zip(row["top"][1:], native["top"][1:], strict=True)),
                          quality=row["kl"] <= .02 and row["nll_excess"] <= .05,
                          speed_vs_four=native["total_s"]/row["total_s"],
                          speed_vs_previous_three=old[i,"three"]["total_s"]/row["total_s"])
            if arm != "native":
                meta = row["refresh"]
                mask = bytes.fromhex(meta["row_bits_le"])
                positions = [j for j in range(n) if mask[j//8] & (1 << (j%8))]
                selected = set(positions)
                if (len(mask) != (n+7)//8 or len(selected) != setup["keep"] or
                        not set(range(64)).union(range(n-64,n)) <= selected):
                    raise ValueError("wrong budget or mandatory rows")
                spans = meta["spans"]
                packed = 0
                covered = 0
                for a,b in spans:
                    count = bisect_left(positions,b)-bisect_left(positions,a)
                    if count <= 0 or a not in selected or b-1 not in selected:
                        raise ValueError("invalid partition")
                    packed += a*count+(b-a)*(b-a+1)//2
                    covered += count
                actual = sum(j+1 for j in positions)
                if (actual != meta["active_pairs"] or packed != meta["partition_pairs"] or
                        covered != len(positions) or packed < actual):
                    raise ValueError("incorrect causal work accounting")
                if arm == "mass":
                    original = {64*j+k for j in old[i,"fixed"]["refresh"]["block_ids"] for k in range(64)}
                    if original != selected or old[i,"fixed"]["top"] != row["top"]:
                        raise ValueError("E083 control mismatch")
                sets[arm] = selected
                metric.update({k:meta[k] for k in ("plan","runs","groups","ranking_device_s","sparse_stage_s")})
                metric.update(actual_causal_fraction=actual/meta["dense_pairs"],
                              partition_causal_fraction=packed/meta["dense_pairs"])
            out[arm] = metric
        best = min(("change_blocks","change_rows"),key=lambda arm:out[arm]["kl"])
        gain = 1-out["mass"]["kl"]/out[best]["kl"]
        extra = out["mass"]["total_s"]/out[best]["total_s"]-1
        books[doc["name"]] = dict(arms=out,better_change=best,mass_kl_reduction=gain,
                                   mass_time_overhead=extra, shared_mass_rows={
                                       s:len(sets["mass"] & p) for s,p in sets.items() if s!="mass"})
    eligible = len(books)==3 and raw[-1].get("reason") is None
    gate = eligible and sum(b["mass_kl_reduction"]>=.20 for b in books.values())>=2 and all(
        b["mass_kl_reduction"]>=-.10 and b["mass_time_overhead"]<=.05 for b in books.values())
    return dict(revision=setup["revision"],books=books,comparison_gate=gate,
                all_mass_quality=eligible and all(b["arms"]["mass"]["quality"] for b in books.values()),
                complete=raw[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("reference",type=Path)
    args=parser.parse_args()
    print(json.dumps(report(args.raw,args.reference),indent=2,allow_nan=False))
