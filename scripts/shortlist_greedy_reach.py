"""Exact reachability of the teacher's top token after a fixed binary score change."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from logit_direction import digest, read
from shortlist_membership import SIZES
from sparse_score_bound import from_bits


def main(args):
    start = perf_counter()
    summary = json.loads(args.report.read_text())
    for path in (args.capture, args.metrics, args.rows):
        if summary["hashes"][str(path)] != digest(path):
            raise ValueError(f"Changed input: {path}")
    metrics = np.load(args.metrics, allow_pickle=False)
    rows = np.load(args.rows, allow_pickle=False)
    target = rows["teacher_top"]
    base = metrics["q4_4__top"]
    if not np.array_equal(target, metrics["teacher_top"]):
        raise ValueError("Different teachers")
    word_rank, gap, can_beat = [], [], []
    checked = 0
    for doc in read(args.capture)[1:-1]:
        path = args.scratch / doc["file"]
        if digest(path) != doc["sha256"]:
            raise ValueError("Changed shallow snapshot")
        delta = summary["fixed_boost"][doc["domain"]]
        with np.load(path, allow_pickle=False) as archive:
            shallow_bits = archive["q4_4"]
        for t, bits in enumerate(shallow_bits):
            j = len(word_rank)
            if (doc["domain"], doc["i"], doc["positions"][t]) != (
                    rows["domain"][j], rows["document"][j], rows["position"][j]):
                raise ValueError("Different prefix")
            s, y = from_bits(bits), int(target[j])
            rank = np.argsort(-s, kind="stable")
            best = int(rank[0])
            if best != base[j]:
                raise ValueError("Shallow top token differs")
            place = int(np.flatnonzero(rank == y)[0]) + 1
            wins = s[y]+delta > s[best] or (s[y]+delta == s[best] and y <= best)
            word_rank.append(place)
            gap.append(s[best]-s[y])
            can_beat.append(wins)
            if t == 0:
                for k in (*SIZES, len(rank)):
                    adjusted = s.copy()
                    if place <= k:
                        adjusted[y] += delta
                    else:
                        adjusted[rank[k:]] += delta
                    if (int(adjusted.argmax()) == y) != (place <= k+1 and wins):
                        raise ValueError("Direct greedy action differs from rank and gap rule")
                    checked += 1
    rank, gap, reachable = np.array(word_rank), np.array(gap), np.array(can_beat)
    if len(rank) != len(target):
        raise ValueError("Incomplete prefix panel")
    result = {}
    for d in summary["domains"]:
        held = rows["domain"] == d
        prior_success = (base == target) & held
        comparisons = {}
        for k in (*SIZES, 65536):
            name = "full" if k == 65536 else f"top{k}"
            best_possible = (rank <= k+1) & reachable & held
            selected = rows[name+"__top"]
            actual = (selected == target) & held
            if (actual & ~best_possible).any():
                raise ValueError("Observed action exceeds theoretical reach")
            comparisons[name] = dict(max_fixed_teacher_hits=int(best_possible.sum()),
                max_unbounded_teacher_hits=int((held & (rank <= k+1)).sum()),
                kl_action_teacher_hits=int(actual.sum()),
                kl_action_text_hits=int((held & (selected == rows["target"])).sum()),
                kl_action_corrected=int((actual & ~prior_success).sum()),
                kl_action_regressed=int((prior_success & ~actual).sum()))
        native = {n: int(((metrics[n+"__top"] == target) & held).sum())
                  for n in ("q4_4", "q4_6", "q4_8", "q3_8", "merged_q4_phase")}
        result[d] = dict(positions=int(held.sum()), ordinary_teacher_hits=native, actions=comparisons)
    with args.output.open("xb") as f:
        np.savez_compressed(f, rank=rank, gap=gap, fixed_delta_can_beat_top=reachable,
                            **{k:rows[k] for k in ("domain","document","position","teacher_top")})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak > 512*2**20 or args.output.stat().st_size > 2**19:
        raise MemoryError("Registered supplemental limit exceeded")
    paths = (args.capture, args.metrics, args.rows, args.report, args.protocol, args.output, Path(__file__))
    print(json.dumps(dict(domains=result, directly_checked=checked, seconds=perf_counter()-start,
        peak_bytes=peak, hashes={str(p):digest(p) for p in paths}), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture","metrics","rows","report","scratch","protocol","output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
