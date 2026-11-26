"""Verify physical writes and evaluate the prefix-selected cut against the same-token controls."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read
from transport_decode_report import paired, verify_control


def report(raw, core, previous, wide, selector):
    runs, depth, before, sparse = map(read, (raw, core, previous, wide))
    if (len({r[0]["revision"] for r in (runs, depth, before, sparse)}) != 1 or
            hashlib.sha256(selector.read_bytes()).hexdigest() != runs[0]["selector_sha256"]):
        raise ValueError("changed reference")
    books = {}
    decision = next(r["replicate_selected"] for r in runs if r["kind"] == "decision")
    for doc in (r for r in runs if r["kind"] == "document"):
        i = doc["i"]
        teacher = paired(depth, i, "full4")
        three = paired(depth, i, "shared3")
        base = paired(sparse, i, "shared4096")
        source = next(r for r in depth if r["kind"] == "document" and r["i"] == i)
        expected = list(dict.fromkeys((0, 24, doc["selected"], 12, doc["opposite"]))) if i == 0 or decision else [0]
        if doc["cuts"] != expected or source["token_sha256"] != doc["token_sha256"] or len(teacher) != 63:
            raise ValueError("missing registered panel or arm")
        outcomes = {}
        for p in expected:
            tokens = [r for r in runs if r["kind"] == "token" and r["i"] == i and r["p"] == p]
            pairs = list(zip(tokens, teacher, strict=True))
            if any((r["j"], r["label"]) != (t["j"], t["label"]) for r, t in pairs):
                raise ValueError("different decode positions")
            if i == 0 and p in (0, 24):
                for r, t in zip(tokens, paired(before, i, "134" if p == 0 else "124"), strict=True):
                    verify_control(r, t)
            arm = next(r for r in runs if r["kind"] == "arm_complete" and r["i"] == i and r["p"] == p)
            slots = [24*d+l for d in range(4) for l in range(24) if d in (0, 3) or d == (1 if l < p else 2)]
            if arm["first_token_kv_slots"] != slots or len(slots) != 72:
                raise ValueError("logical depth mismatch")
            kl, nll, ms = mean(r["kl"] for r in tokens), mean(r["nll"] for r in tokens), median(r["ms"] for r in tokens[7:])
            if (kl, nll, ms) != (arm["kl"], arm["nll"], arm["median_ms"]):
                raise ValueError("inconsistent online summary")
            outcomes[p] = dict(kl=kl, nll_excess=mean(r["nll"]-t["nll"] for r,t in pairs),
                               top_matches=sum(r["top"] == t["top"] for r,t in pairs), median_ms=ms,
                               kl_reduction_over_123=1-kl/mean(r["kl"] for r in three),
                               speed_over_wide=median(r["ms"] for r in base[7:])/ms)
        if i == 0:
            selected = doc["selected"]
            a, b = outcomes[selected], outcomes[0]
            keep = (a["kl"] <= .8*min(v["kl"] for p,v in outcomes.items() if p != selected)
                    and a["nll_excess"] <= b["nll_excess"]+.03 and a["median_ms"] <= 1.05*b["median_ms"])
            if keep != decision:
                raise ValueError("wrong replication gate")
        books[doc["name"]] = dict(selected=doc["selected"], arms=outcomes)
    times = [r["seconds"] for r in runs if r["kind"] == "document_complete"]
    if (len(times) != 2 and times[0] <= 80) or runs[-1]["seconds"] > 150:
        raise ValueError("unexplained resource decision")
    return dict(revision=runs[0]["revision"], books=books, replicate_selected=decision,
                book_seconds=times, total_seconds=runs[-1]["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "core", "previous", "wide", "selector"):
        parser.add_argument(name, type=Path)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2))
