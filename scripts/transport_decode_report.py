"""Pair the causal decoder outputs with the native, shallow, and deep-history controls."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read


def paired(rows, book, arm):
    return [r for r in rows if r["kind"] == "token" and r["i"] == book and r["arm"] == arm]


def verify_control(actual, reference):
    if actual["top"] != reference["top"] or any(abs(actual[k] - reference[k]) > 1e-4 for k in ("kl", "nll")):
        raise ValueError("a native control changed")


def report(raw, core, wide, history, refit):
    measured, native, sparse, probes = map(read, (raw, core, wide, history))
    revision = measured[0]["revision"]
    if any(r[0]["revision"] != revision for r in (native, sparse, probes, read(refit))):
        raise ValueError("different revisions")
    if hashlib.sha256(refit.read_bytes()).hexdigest() != measured[0]["reference_hash"]:
        raise ValueError("different prefix fit")
    books = {}
    for doc in (r for r in measured if r["kind"] == "document"):
        i = doc["i"]
        for reference in (native, sparse):
            old = next(r for r in reference if r["kind"] == "document" and r["i"] == i)
            if old["token_sha256"] != doc["token_sha256"]:
                raise ValueError("different text")
        teacher = paired(native, i, "full4")
        reference_three = paired(native, i, "shared3")
        reference_four = paired(sparse, i, "shared4096")
        history_tokens = [r for r in probes if r["kind"] == "token" and r["i"] == i]
        if [r["j"] for r in teacher] != list(range(63)) or max(doc["recovered_relative_sse"].values()) >= .002:
            raise ValueError("incomplete or inaccurate calibration")
        outcome = {}
        for arm in [*doc["arms"], "wide4_reference"]:
            samples = reference_four if arm == "wide4_reference" else paired(measured, i, arm)
            pairs = list(zip(samples, teacher, strict=True))
            if any((r["j"], r["label"]) != (t["j"], t["label"]) for r, t in pairs):
                raise ValueError("different next-token targets")
            kl = mean(r["kl"] for r in samples)
            ms = median(r["ms"] for r in samples[measured[0]["warmup"]:])
            if arm != "wide4_reference":
                saved = next(r for r in measured if r["kind"] == "arm_complete" and (r["i"], r["arm"]) == (i, arm))
                if (saved["kl"], saved["median_ms"]) != (kl, ms):
                    raise ValueError("online summary disagrees")
            if arm == "123":
                for r, t in zip(samples, reference_three, strict=True):
                    verify_control(r, t)
            if arm == "14" and history_tokens:
                for r, t in zip(samples, history_tokens, strict=True):
                    if r["j"] != t["j"] or r["label"] != t["label"]:
                        raise ValueError("mismatched history probe")
                    verify_control(r, t["arms"]["fourth_history"])
            outcome[arm] = dict(kl=kl, nll_excess=mean(r["nll"] - t["nll"] for r, t in pairs),
                                teacher_top_matches=sum(r["top"] == t["top"] for r, t in pairs),
                                median_ms=ms, requires_current_teacher=(arm == "true_h3"))
        books[doc["name"]] = dict(tokens=len(teacher), inverse_sse=doc["recovered_relative_sse"], arms=outcome)
    first = next(iter(books.values()))["arms"]
    best = min(("own_endpoint", "own_phase"), key=lambda a: first[a]["kl"])
    keep = [best, "other_endpoint"] if first[best]["kl"] <= .8 * first["14"]["kl"] else []
    stop = not keep and min(first[a]["kl"] for a in ("124", "134")) > .8 * first["123"]["kl"]
    decision = next(r for r in measured if r["kind"] == "decision")
    if decision["second_book_fitted"] != keep or decision["quality_stop"] != stop:
        raise ValueError("inconsistent replication gate")
    times = [r["seconds"] for r in measured if r["kind"] == "document_complete"]
    gate = next((r["reason"] for r in measured if r["kind"] == "gate"), None)
    if (len(books) == 1 and not (stop or times[0] > 90)) or measured[-1]["seconds"] > 180:
        raise ValueError("unexplained stop or exceeded hard limit")
    return dict(revision=revision, books=books, decision=decision, gate=gate, charged_book_seconds=times,
                charged_total_seconds=measured[-1]["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "core", "wide", "history", "refit"):
        parser.add_argument(name, type=Path)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2))
