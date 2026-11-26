"""Check every selected prefix and summarize the attainable KL and numerical controls."""

import argparse
import json
from pathlib import Path
from statistics import mean

from logit_direction import digest, read
from observed_successors_report import interval


def report(capture_path, bounds_path, reference_path):
    capture, bounds, reference = (read(p) for p in (capture_path, bounds_path, reference_path))
    if (bounds[0]["capture_sha256"] != digest(capture_path)
            or bounds[0]["reference_sha256"] != digest(reference_path)
            or bounds[-1]["positions"] != capture[-1]["positions"]):
        raise ValueError("incomplete or mismatched sources")
    expected = {(r["corpus"], r["i"], t) for r in capture[1:-1] for t in r["positions"]}
    originals = {(r["corpus"], r["i"], r["t"]): r for r in reference[1:-1]}
    for row in bounds[1:-1]:
        key = row["corpus"], row["i"], row["t"]
        expected.remove(key)
        if row["native"] != originals[key]["native"] or row["target"] != originals[key]["target"]:
            raise ValueError("native reference differs")
        for arm in row["arms"].values():
            if not (0 <= arm["lower"] <= arm["upper"] <= row["native"]["native4"]["kl"] + 1e-5):
                raise ValueError("inconsistent KL bound")
    if expected or len(bounds) - 2 != 448:
        raise ValueError("selected positions differ")
    domains = {}
    for corpus in ("wiki_test", "pg19"):
        docs = [r for r in capture[1:-1] if r["corpus"] == corpus]
        rows = [r for r in bounds[1:-1] if r["corpus"] == corpus]
        native = {key: mean(r["native"][key]["kl"] for r in rows) for key in rows[0]["native"]}
        methods = {}
        for name in rows[0]["arms"]:
            data = [r["arms"][name] for r in rows]
            methods[name] = dict(lower=mean(a["lower"] for a in data), upper=mean(a["upper"] for a in data),
                max_gap=max(a["upper"] - a["lower"] for a in data),
                saturated_positions=sum(a["saturated"] > 0 for a in data))
        diffs = {}
        for name in ("native5", "joint_scrambled"):
            per_doc = []
            for doc in docs:
                group = [r for r in rows if r["i"] == doc["i"]]
                comparator = (r["native"][name]["kl"] if name == "native5" else r["arms"][name]["upper"]
                              for r in group)
                per_doc.append(mean(r["arms"]["joint"]["upper"] - v
                                    for r, v in zip(group, comparator, strict=True)))
            diffs["joint_minus_" + name] = dict(mean=mean(per_doc), doc_interval=interval(per_doc))
        zero = [v for d in docs for v in d["zero_kl"]]
        domains[corpus] = dict(positions=len(rows), documents=len(docs), native_kl=native, arms=methods,
            paired_kl=diffs, mean_zero_kl=mean(zero), max_zero_kl=max(zero),
            zero_matches=sum(d["zero_matches"] for d in docs),
            max_explicit_attention_error=max(v for d in docs for v in d["explicit_history_relative"]),
            max_telescope_error=max(v for d in docs for v in d["telescope"]))
    return dict(capture_sha256=digest(capture_path), bounds_sha256=digest(bounds_path),
        reference_sha256=digest(reference_path), revision=capture[0]["revision"],
        wiki_revision=capture[0]["wiki_revision"], coefficient_box=bounds[0]["bounds"],
        capture_seconds=capture[-1]["seconds"], solve_seconds=bounds[-1]["seconds"],
        scratch_bytes=capture[-1]["disk_bytes"], corpora=domains)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture_path", "bounds_path", "reference_path"):
        parser.add_argument(name, type=Path)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2, allow_nan=False))
