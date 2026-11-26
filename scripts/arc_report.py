"""Report paired raw and length-normalized answer accuracy at each real recurrence depth."""

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev


def accuracy(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    qs = [r for r in rows if r["kind"] == "question"]
    if (rows[-1]["kind"] != "complete" or len(qs) != rows[0]["samples"]
            or len(set(r["id"] for r in qs)) != len(qs)):
        raise ValueError("incomplete or duplicated task evaluation")
    out = {"n": len(qs), "accuracy": {}, "paired": {}, "oracle_two_depth": {}}
    for norm in (False, True):
        metric = "acc_norm" if norm else "acc"
        correct, predictions = {}, {}
        for depth in rows[0]["depths"]:
            c, picked = [], []
            for row in qs:
                scores = row["scores"][str(depth)]
                if norm:
                    scores = [s/n for s, n in zip(scores, row["char_lengths"])]
                answer = max(range(len(scores)), key=scores.__getitem__)
                picked.append(answer)
                c.append(int(answer == row["gold"]))
            correct[depth] = c
            predictions[depth] = picked
        out["accuracy"][metric] = {d: {"correct": sum(c), "fraction": mean(c)} for d, c in correct.items()}
        out["paired"][metric] = {}
        for ref in (8, 16, 32):
            diffs = {}
            for d, c in correct.items():
                change = [x-y for x, y in zip(c, correct[ref])]
                avg = mean(change)
                radius = 1.96*stdev(change)/sqrt(len(qs))
                diffs[d] = dict(delta=avg, paired_normal_95=[avg-radius, avg+radius],
                                wins=change.count(1), losses=change.count(-1))
            out["paired"][metric][ref] = diffs
        oracle = {}
        for d, p in predictions.items():
            different = sum(a != b for a, b in zip(p, predictions[32]))
            expected = d + (32-d)*different/len(qs)
            oracle[d] = dict(questions_changing_answer=different, mean_core_calls=expected,
                             ideal_core_only_speed=32/expected)
        out["oracle_two_depth"][metric] = oracle
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    print(json.dumps(accuracy(p.parse_args().raw), indent=2, allow_nan=False))
