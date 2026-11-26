"""Recompute the fixed early-selected cut and its late-prefix decision from grouped observations."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def scaled_distance(row):
    grouped = [mean(col) for col in zip(*row["position_groups"], strict=True)]
    heads = [mean(col) for col in zip(*row["heads"], strict=True)]
    if len(grouped) != 4 or len(row["position_groups"]) != 16 or max(abs(a-b) for a,b in zip(grouped, heads, strict=True)) > 1e-8:
        raise ValueError("inconsistent observations")
    k, k_control, v, v_control = grouped
    if min(k_control, v_control) < 1e-6:
        raise ValueError("degenerate shuffled control")
    return (k / k_control + v / v_control) / 2


def report(raw):
    data = read(raw)
    books = {}
    for doc in (r for r in data if r["kind"] == "document"):
        early, late = doc["positions"]["early"], doc["positions"]["late"]
        if not (len(set(early)) == 512 and len(set(late)) == 256 and 128 <= min(early) <= max(early) < 24576
                and 28608 <= min(late) <= max(late) < data[0]["prefix"]):
            raise ValueError("invalid temporal partition")
        scores = {}
        for split in doc["positions"]:
            rows = [r for r in data if r["kind"] == "phase" and r["i"] == doc["i"] and r["split"] == split]
            if [r["p"] for r in rows] != list(range(25)):
                raise ValueError("missing phase")
            scores[split] = [scaled_distance(r) for r in rows]
        best = min(range(1, 24), key=scores["early"].__getitem__)
        worst = max(range(1, 24), key=scores["early"].__getitem__)
        relative = {split: s[best] / min(s[0], s[24]) for split, s in scores.items()}
        books[doc["name"]] = dict(selected=best, opposite=worst, scores=scores, ratio_to_best_edge=relative,
                                  eligible=max(relative.values()) <= .8)
    if len(books) != 2:
        raise ValueError("missing second book")
    return dict(revision=data[0]["revision"], seconds=data[-1]["seconds"], books=books,
                advance=all(book["eligible"] for book in books.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    print(json.dumps(report(parser.parse_args().raw), indent=2))
