"""Check the shared-prefix response experiment and recompute errors and byte ratios from its raw samples."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


MODES = ("small", "wide", "hold", "forecast", "interpolated", "plane", "identity")


def report(raw, questions, bounds):
    rows = read(raw)
    spec = json.loads(questions.read_text())
    price = json.loads(bounds.read_text())
    setup, end = rows[0], rows[-1]
    if (setup["kind"] != "setup" or setup["revision"] != spec["revision"] or
            setup["revision"] != price["revision"] or setup["prefix"] != spec["prefix"] or
            setup["cpu_error"] > 1e-9 or (setup["keep"], setup["wide"]) != (1024, 4096) or
            setup["queries"] != [0, 2, 4, 6] or end["kind"] != "complete" or end["seconds"] > 135):
        raise ValueError("different experiment or incomplete timing")
    docs = [r for r in rows if r["kind"] == "document"]
    times = [r for r in rows if r["kind"] == "document_complete"]
    if ([r["i"] for r in docs] != list(range(len(docs))) or
            [r["i"] for r in times] != list(range(len(docs))) or len(docs) not in (1, 2) or
            ((times[0]["seconds"] > 62) != (len(docs) == 1))):
        raise ValueError("panel and time rule do not match")
    fixed = price["head_bytes"] + 4 * (price["per_loop_attention_matrices"] + price["per_loop_ffn_matrices"])
    kv = price["per_loop_kv_all"] * (spec["prefix"] - 1) / price["length"]
    directory = price["first_loop_key_directory"] * spec["prefix"] / price["length"]
    full = fixed + 4 * kv
    books = {}
    for doc, book in zip(docs, spec["books"]):
        if doc["name"] != book["name"] or doc["token_sha256"] != book["token_sha256"]:
            raise ValueError("book or tokenization does not match")
        probes = [r for r in rows if r["kind"] == "probe" and r["i"] == doc["i"]]
        expected = ["natural", *(book["questions"][j]["id"] for j in setup["queries"])]
        if ([r["label"] for r in probes] != expected or probes[0]["positions"] != list(range(29)) or
                any(r["positions"] != [28] for r in probes[1:])):
            raise ValueError("missing question or wrong selected positions")
        for r in probes:
            if [l["layer"] for l in r["layers"]] != list(range(24)):
                raise ValueError("missing physical layer")
            for layer in r["layers"]:
                errors = layer["errors"]
                if (set(errors) != set(MODES) or min(errors.values()) < 0 or layer["energy"] <= 0 or
                        errors["identity"] > max(1e-12, 1e-9 * layer["energy"]) or
                        not 0 < layer["single"] <= layer["union"] <= 1):
                    raise ValueError("inconsistent error, support or energy")
        tasks = {}
        for task, samples in (("continuation", probes[:1]), ("decision", probes[1:])):
            layers = [l for row in samples for l in row["layers"]]
            energy = sum(l["energy"] for l in layers)
            errors = {mode: sum(l["errors"][mode] for l in layers) / energy for mode in MODES}
            covered = {key: mean(l[key] for l in layers) for key in ("single", "union")}
            tasks[task] = dict(
                evaluated_positions=sum(len(r["positions"]) for r in samples), normalized_squared_error=errors,
                gain_over_wide={k: 1 - errors[k] / errors["wide"] for k in ("hold", "forecast", "interpolated", "plane")},
                gain_over_hold={k: 1 - errors[k] / errors["hold"] for k in ("forecast", "interpolated", "plane")},
                fraction_q_change_in_plane=1 - sum(l["q_remaining"] for l in layers) / sum(l["q_total"] for l in layers),
                covered_prefix=covered,
                ideal_full_to_candidate_payload={k: full / (fixed + (3 + u) * kv + directory) for k, u in covered.items()},
            )
        books[doc["name"]] = tasks
    cells = [r for pair in books.values() for r in pair.values()]
    observed = {mode: all(r["gain_over_wide"][mode] >= .25 and
                          (mode == "hold" or r["gain_over_hold"][mode] >= .15) for r in cells)
                for mode in ("hold", "forecast", "interpolated", "plane")}
    return dict(revision=setup["revision"], device=setup["device"], seconds=end["seconds"], book_seconds=times,
                common_weight_bytes=fixed, prefix_kv_bytes=kv, directory_bytes=directory,
                assumed_full_read_bytes=full, books=books, complete_panel=len(cells) == 4,
                criteria_in_observed_tasks=observed, decisions={mode: len(cells) == 4 and ok for mode, ok in observed.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "questions", "bounds"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.raw, args.questions, args.bounds), indent=2, allow_nan=False))
