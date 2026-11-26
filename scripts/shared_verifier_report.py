"""Count verification bubbles and distinct logical reads on an observed greedy trajectory."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def costs(rows, hits, weights, directory, head, unit, extra, fork):
    width = [r["width"] for r in rows]
    kv = [w * unit for w in width]
    # Start on the first known input and flush the last verifier without a new draft.
    total = 2 * weights + 2 * kv[0] + directory + head + 2 * weights + 2 * kv[-1] + head
    empty_extra = kv[0]
    for j in range(1, len(rows)):
        total += 2 * weights + 2 * kv[j-1] + 2 * kv[j] + directory + head
        if not hits[j-1]:
            total += 2 * weights + 2 * kv[j] + directory + head
            empty_extra += kv[j]
        if fork and extra in ("shared_best", "shared_worst"):
            overlap = mean(x for layer in rows[j]["shared"] for x in layer)
            if hits[j-1]:
                total += (width[j] - overlap) * unit
            elif extra == "shared_worst":
                total += kv[j]
    if fork and extra != "free":
        total += empty_extra
    return total


def report(raw, bounds):
    run = read(raw)
    ledger = json.loads(bounds.read_text())
    if run[0]["revision"] != ledger["revision"] or run[0]["remote_words"] != 4096:
        raise ValueError("different model or working set")
    setup = run[0]
    weights = ledger["per_loop_attention_matrices"] + ledger["per_loop_ffn_matrices"]
    directory, head = ledger["first_loop_key_directory"], ledger["head_bytes"]
    unit = ledger["per_loop_kv_all"] // ledger["length"]
    books = {}
    for doc in (r for r in run if r["kind"] == "document"):
        i = doc["i"]
        rows = [r for r in run if r["kind"] == "token" and r["i"] == i]
        checked = next(r for r in run if r["kind"] == "document_complete" and r["i"] == i)
        controls = [r for r in run if r["kind"] == "control" and r["i"] == i]
        if {(r["j"],r["arm"]) for r in controls} != {(j,arm) for j in range(4) for arm in ("shared2","shared4096")}:
            raise ValueError("incomplete original controls")
        errors = checked["max_reference_errors"]
        if len(errors) != len(rows) or max(errors) > .001 or not checked["exact_target_tokens"]:
            raise ValueError("invalid full-vocabulary control")
        if len(rows) != setup["limit"] and not checked["ends_at_eos"]:
            raise ValueError("incomplete greedy trajectory")
        for j, r in enumerate(rows):
            pos = setup["prefix"] + j
            expected = doc["start_token"] if j == 0 else rows[j-1]["target"]
            if r["j"] != j or r["token"] != expected or r["width"] != 4096 + 16 + pos - (pos//16-1)*16 + 1:
                raise ValueError("incorrect input or attention width")
            shared = r["shared"]
            if j == 0:
                if shared is not None:
                    raise ValueError("initial position cannot share with a verifier")
            elif (len(shared) != 24 or any(len(layer) != doc["heads"] for layer in shared)
                  or any(x < 0 or x > min(r["width"], rows[j-1]["width"]) for layer in shared for x in layer)):
                raise ValueError("invalid adjacent support intersection")
        early = [r["early"]["top"] == r["target"] for r in rows]
        late = [r["late"]["top"] == r["target"] for r in rows]
        agreement = {name: hits for name, hits in (
            ("early", early), ("late", late),
            ("margin", [b if r["late"]["margin"] > r["early"]["margin"] else a
                        for r, a, b in zip(rows, early, late, strict=True)]),
            ("oracle", [a or b for a, b in zip(early, late, strict=True)]))}
        sequential = sum(4 * (weights + r["width"]*unit) + directory + head for r in rows)
        parameters = (weights, directory, head, unit)
        base = costs(rows, early, *parameters, extra="free", fork=False)
        arms = {}
        for arm, hits in agreement.items():
            scenarios = {}
            for extra in ("free", "pending_free", "shared_best", "shared_worst"):
                total = costs(rows, hits, *parameters, extra, fork=arm != "early")
                scenarios[extra] = dict(bytes_per_output=total/len(rows), relative_to_early=base/total,
                                        relative_to_sequential=sequential/total)
            arms[arm] = dict(hits=sum(hits), recoveries=sum(not ok for ok in hits[:-1]), scenarios=scenarios)
        shared_fraction = [mean(x for layer in r["shared"] for x in layer) / r["width"] for r in rows[1:]]
        eligible = [a for a in ("late", "margin")
                    if arms[a]["scenarios"]["shared_worst"]["relative_to_early"] >= 1.15
                    and arms[a]["scenarios"]["shared_worst"]["relative_to_sequential"] >= 1.3]
        books[doc["name"]] = dict(outputs=len(rows), max_control_error=max(errors), ends_at_eos=checked["ends_at_eos"],
                                  current_kv_fraction_in_previous=mean(shared_fraction) if shared_fraction else None,
                                  late_only_hits=sum(b and not a for a, b in zip(early, late, strict=True)),
                                  early_only_hits=sum(a and not b for a, b in zip(early, late, strict=True)),
                                  sequential_bytes_per_output=sequential/len(rows), arms=arms,
                                  eligible=eligible, seconds=checked["seconds"])
    times = [b["seconds"] for b in books.values()]
    if (len(books) == 1 and times[0] <= 70) or run[-1]["seconds"] > 130:
        raise ValueError("invalid resource record")
    return dict(revision=setup["revision"], weights=weights, kv_per_position=unit, first_directory=directory,
                head=head, books=books, seconds=run[-1]["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "bounds"):
        parser.add_argument(name, type=Path)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2))
