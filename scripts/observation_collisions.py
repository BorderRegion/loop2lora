"""Exact empirical optimal recovery on recurring unrounded history-response observations."""

import argparse
from collections import Counter, defaultdict
import json
from math import fsum, isclose
from pathlib import Path

import numpy as np

from logit_direction import digest
from source_margin_response import CORPORA, load_documents


INTERFACES = ("responses", "responses_and_margins", "responses_margins_and_tokens")
TARGETS = ("all_values", "native_eight")


def observations(documents):
    result = defaultdict(list)
    for (corpus, i), doc in documents.items():
        first, second = doc["steps"]
        for t, (one, pair) in enumerate(zip(first["regions"].tolist(), doc["pair"].tolist(), strict=True)):
            base = float(second["anchor"][t])
            feature = tuple(one)
            margins = (*feature, float(doc["shallow"][t]), base, int(pair[0] < pair[1]))
            actual = {"all_values": float(second["total"][t]), "native_eight": float(doc["teacher"][t]) - base}
            result[corpus].append(dict(i=i, position=t, token_sha256=doc["token_sha256"], pair=pair,
                                       features=(feature, margins, (*margins, *pair)), base=base, changes=actual,
                                       native_winner=int(doc["teacher_id"][t])))
    return result


def group_by(rows, level):
    groups = defaultdict(list)
    for r in rows:
        groups[r["features"][level]].append(r)
    return groups


def first_wins(margin, row):
    return margin > 0 or (margin == 0 and row["pair"][0] < row["pair"][1])


def summarize_example(row, target):
    change = row["changes"][target]
    return {k: row[k] for k in ("i", "position", "token_sha256", "pair", "base", "native_winner")} | {
        "change": change, "final_margin": row["base"] + change}


def optimal(groups, target):
    energy, error, unavoidable, max_radius = 0., 0., 0, 0.
    best_witness, best_gap = None, -1.
    for key, rows in groups.items():
        y = [r["changes"][target] for r in rows]
        center = fsum(y) / len(y)
        within = fsum((v - center) ** 2 for v in y)
        squares = fsum(v * v for v in y)
        error += within
        energy += squares
        max_radius = max(max_radius, (max(y) - min(y)) / 2)
        # This second computation also covers one-element groups.
        if not isclose(within, squares - len(y) * center * center, abs_tol=1e-10):
            raise ValueError("group-mean identity failed")
        positives = sum(first_wins(r["base"] + v, r) for r, v in zip(rows, y, strict=True))
        unavoidable += min(positives, len(y) - positives)
        if target != "native_eight" or len(rows) == 1:
            continue
        # Only genuinely opposite full-vocabulary winners with strict nonzero margins.
        plus = [r for r in rows if r["native_winner"] == r["pair"][0] and r["base"] + r["changes"][target] > 0]
        minus = [r for r in rows if r["native_winner"] == r["pair"][1] and r["base"] + r["changes"][target] < 0]
        if not plus or not minus:
            continue
        a = max(plus, key=lambda r: r["base"] + r["changes"][target])
        b = min(minus, key=lambda r: r["base"] + r["changes"][target])
        gap = min(a["base"] + a["changes"][target], -(b["base"] + b["changes"][target]))
        if gap > best_gap:
            best_gap = gap
            best_witness = dict(observation=key, min_absolute_margin=gap, examples=[
                summarize_example(a, target), summarize_example(b, target)])
    return dict(energy=energy, minimum_sse=error, maximum_explained=1 - error / energy,
                unavoidable_pair_errors=unavoidable, largest_group_minimax_radius=max_radius,
                opposite_native_winners=best_witness)


def transfer(rows, training, groups, level, target):
    x = np.asarray([r["features"][0] for r in training], dtype=float)
    y = np.asarray([r["changes"][target] for r in training])
    linear = np.linalg.lstsq(x, y, rcond=None)[0]
    lookup = {k: fsum(r["changes"][target] for r in v) / len(v) for k, v in groups.items()}
    truth = np.asarray([r["changes"][target] for r in rows])
    linear_only = np.asarray([r["features"][0] for r in rows]) @ linear
    mixed = np.asarray([lookup.get(r["features"][level], l) for r, l in zip(rows, linear_only, strict=True)])
    def scores(values):
        agreement = sum(first_wins(r["base"] + float(v), r) == first_wins(r["base"] + r["changes"][target], r)
                        for r, v in zip(rows, values, strict=True))
        return dict(explained=1 - float((truth - values) @ (truth - values)) / float(truth @ truth),
                    pair_agree=agreement)
    return dict(seen=sum(r["features"][level] in lookup for r in rows), coefficients=linear.tolist(),
                lookup_with_fallback=scores(mixed), linear_only=scores(linear_only))


def run(args):
    setup, documents = load_documents(args.raw, args.reference)
    records = observations(documents)
    report = dict(source_sha256=digest(args.raw), reference_sha256=digest(args.reference),
                  model_revision=setup["revision"], wiki_revision=setup["wiki_revision"],
                  wiki_test_sha256=setup["wiki_test_sha256"], pg19_panel_sha256=setup["pg19_panel_sha256"],
                  numpy=np.__version__, corpora={})
    for corpus, other in (CORPORA, CORPORA[::-1]):
        results = {}
        rows, training = records[corpus], records[other]
        previous = {}
        for level, name in enumerate(INTERFACES):
            groups, remote = group_by(rows, level), group_by(training, level)
            sizes = Counter(len(v) for v in groups.values())
            result = dict(n=len(rows), distinct=len(groups), repeated_positions=len(rows) - sizes[1],
                          group_sizes=dict(sorted(sizes.items())), trained_elsewhere=other, targets={})
            for target in TARGETS:
                optimum = optimal(groups, target)
                if target in previous and (optimum["minimum_sse"] > previous[target]["minimum_sse"] + 1e-9
                                           or optimum["unavoidable_pair_errors"] > previous[target]["unavoidable_pair_errors"]):
                    raise ValueError("refining observations increased the empirical oracle loss")
                previous[target] = optimum
                result["targets"][target] = dict(oracle=optimum, cross_corpus=transfer(rows, training, remote, level, target))
            results[name] = result
        report["corpora"][corpus] = results
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for filename in ("raw", "reference"):
        parser.add_argument(filename, type=Path)
    output = json.dumps(run(parser.parse_args()), indent=2, allow_nan=False)
    if len(output.encode()) > 256 * 1024:
        raise ValueError("evidence exceeds the protocol limit")
    print(output)
