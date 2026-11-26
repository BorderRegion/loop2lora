"""Recompute cost, exact greedy prefix and same-input divergences of the two-lane decoder."""

import argparse
import json
from pathlib import Path
from statistics import median

from core_depth_report import read


def report(raw, trajectory):
    rows, old = read(raw), read(trajectory)
    setup = rows[0]
    if (setup["revision"] != old[0]["revision"] or setup["width"] != old[0]["remote_words"] or
            setup["count"] != 32 or setup["prefix"] != old[0]["prefix"] or rows[-1]["seconds"] > 130):
        raise ValueError("changed target, trajectory or budget")
    docs = [r for r in rows if r["kind"] == "document"]
    times = [r for r in rows if r["kind"] == "document_complete"]
    if (len(docs) not in (1, 2) or [r["i"] for r in times] != list(range(len(docs))) or
            ((times[0]["seconds"] > 55) != (len(docs) == 1))):
        raise ValueError("missing run or invalid resource decision")
    books = {}
    for doc in docs:
        i = doc["i"]
        prior = next(r for r in old if r["kind"] == "document" and r["name"] == doc["name"])
        if (prior["token_sha256"] != doc["token_sha256"] or prior["start_token"] != doc["start_token"] or
                doc["order"] != (["paired", "serial"] if i else ["serial", "paired"])):
            raise ValueError("different prompt, initial token or timing order")
        targets = [r["target"] for r in old if r["kind"] == "token" and r["i"] == prior["i"]][:32]
        result = {}
        for mode in ("serial", "paired", "split"):
            data = [r for r in rows if r["kind"] == "token" and r["i"] == i and r["mode"] == mode]
            if not data and mode == "split":
                continue
            if (not data or [r["j"] for r in data] != list(range(len(data))) or
                    (mode != "split" and len(data) != 32 and data[-1]["top"] != setup["eos"])):
                raise ValueError("incomplete generation")
            common = True
            prefix = 0
            for r, target in zip(data, targets):
                if (r["ref"] != target or r["seconds"] <= 0 or r["same_input"] != common or
                        ((r["kl"] is None) == common)):
                    raise ValueError("wrong reference or comparisons after generation diverged")
                common = common and r["top"] == target
                prefix += int(common)
            if mode == "serial" and (prefix != 32 or any(r["redo"] for r in data)):
                raise ValueError("reference no longer matches the committed greedy trajectory")
            total = sum(r["seconds"] for r in data)
            error_beats = sum(r["seconds"] for r in data if r["redo"])
            result[mode] = dict(outputs=len(data), consecutive_matching_outputs=prefix, total_seconds=total,
                                ms_per_output=1000 * total / len(data), redos=sum(r["redo"] for r in data),
                                max_kl_common_inputs=max(r["kl"] for r in data if r["same_input"]),
                                common_inputs=sum(r["same_input"] for r in data),
                                seconds_in_beats_with_redo=error_beats,
                                ratio_if_entire_redo_beats_free=total / (total - error_beats),
                                median_interior_ms=median([r["seconds"] * 1000 for r in data[1:-1]] or
                                                          [1000 * total / len(data)]))
        a, b = result["serial"], result["paired"]
        speed = a["ms_per_output"] / b["ms_per_output"]
        quality = b["consecutive_matching_outputs"] == 32 and b["max_kl_common_inputs"] <= .01
        split = result.get("split")
        if (b["consecutive_matching_outputs"] != len(targets)) != (split is not None):
            raise ValueError("missing numerical control")
        repair = None if split is None else split["consecutive_matching_outputs"] > b["consecutive_matching_outputs"]
        books[doc["name"]] = dict(arms=result, speed=speed, quality=quality, eligible=quality and speed >= 1.10,
                                  reached_1_30=quality and speed >= 1.30, split_recovers_first_disagreement=repair)
    return dict(revision=setup["revision"], seconds=rows[-1]["seconds"], books=books,
                panel_eligible=len(docs) == 2 and all(r["eligible"] for r in books.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "trajectory"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(report(args.raw, args.trajectory), indent=2, allow_nan=False))
