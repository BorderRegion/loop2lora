"""Test additivity and one-to-two-step transfer of causal history effects on a fixed token pair."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest, read


REGIONS = ("self", "near", "far")
SOURCES = ("anchor", *REGIONS, "past", "all", "lag")
CORPORA = ("wiki_test", "pg19")


def choose_first(margin, pair):
    return (margin > 0) | ((margin == 0) & (pair[:, 0] < pair[:, 1]))


def responses(margins):
    anchor = margins["anchor"]
    regions = np.column_stack([margins[name] - anchor for name in REGIONS])
    total = margins["all"] - anchor
    past = margins["past"] - anchor
    near_far = past - regions[:, 1] - regions[:, 2]
    self_past = total - regions[:, 0] - past
    np.testing.assert_allclose(regions.sum(1) + near_far + self_past, total, atol=1e-12, rtol=0)
    return dict(anchor=anchor, regions=regions, total=total, past=past, lag=margins["lag"] - anchor,
                near_far=near_far, self_past=self_past)


def load_documents(raw_path, reference_path):
    raw, reference = read(raw_path), read(reference_path)
    if (raw[-1].get("positions") != 3584 or reference[-1]["kind"] != "complete"
            or raw[0]["reference_sha256"] != digest(reference_path)
            or raw[0]["revision"] != reference[0]["revision"]):
        raise ValueError("incorrect study or incomplete evidence")
    reference_docs = {(r["corpus"], r["i"]): r for r in reference if r["kind"] == "document"}
    reference_choices = {(r["corpus"], r["i"], r["arm"]): r["chosen"]
                         for r in reference if r["kind"] == "arm" and r["arm"] in ("bf4", "bf8")}
    metadata = {(r["corpus"], r["i"]): r for r in raw if r["kind"] == "document"}
    arms = {(r["corpus"], r["i"], r["arm"]): r for r in raw if r["kind"] == "arm"}
    if (set(metadata) != set(reference_docs) or len(metadata) != raw[-1]["documents"]
            or len(arms) != sum(r["kind"] == "arm" for r in raw)):
        raise ValueError("missing documents or duplicate arms")
    documents = {}
    for key, doc in sorted(metadata.items()):
        old = reference_docs[key]
        if any(doc[k] != old[k] for k in ("token_sha256", "seed", "labels")):
            raise ValueError("unmatched source prefix")
        pair = np.asarray(doc["pair"], dtype=int)
        if pair.shape != (len(doc["labels"]), 2) or np.any(pair[:, 0] == pair[:, 1]):
            raise ValueError("malformed shallow candidates")

        def margin(name):
            arm = arms[(*key, name)]
            values = np.asarray(arm["margin"], dtype=float)
            chosen = np.asarray(arm["chosen"])
            inside = (pair == chosen[:, None]).any(1)
            recovered = np.where(choose_first(values, pair), pair[:, 0], pair[:, 1])
            if not np.isfinite(values).all() or np.any(recovered[inside] != chosen[inside]):
                raise ValueError("stored margin or tie order disagrees with the full vocabulary")
            return values

        for depth in (4, 8):
            if arms[(*key, f"native{depth}")]["chosen"] != reference_choices[(*key, f"bf{depth}")]:
                raise ValueError("native predictions differ from independent archive")
        shallow = margin("native4")
        np.testing.assert_array_equal(pair[:, 0], arms[(*key, "native4")]["chosen"])
        steps = [responses({s: margin(f"wide_{s}{k}") for s in SOURCES}) for k in (1, 2)]
        documents[key] = dict(pair=pair, shallow=shallow, teacher=margin("native8"),
                              teacher_id=np.asarray(arms[(*key, "native8")]["chosen"]),
                              steps=steps, token_sha256=doc["token_sha256"])
    if [sum(len(d["pair"]) for (c, _), d in documents.items() if c == corpus) for corpus in CORPORA] != [1536, 2048]:
        raise ValueError("changed corpus sizes")
    return raw[0], documents


def fit(documents):
    observations = np.concatenate([d["steps"][0]["regions"] for d in documents])
    target = np.concatenate([d["steps"][1]["total"] for d in documents])
    coefficients, _, rank, _ = np.linalg.lstsq(observations, target, rcond=None)
    residual = target - observations @ coefficients
    if np.linalg.norm(observations.T @ residual) > 1e-10 * np.linalg.norm(observations) * np.linalg.norm(target):
        raise ValueError("least squares normal equation failed")
    return coefficients, int(rank)


def compare(doc, step, estimate, mask):
    pair = doc["pair"][mask]
    baseline = step["anchor"][mask]
    actual, estimate = step["total"][mask], estimate[mask]
    before = choose_first(baseline, pair)
    after = choose_first(baseline + actual, pair)
    predicted = choose_first(baseline + estimate, pair)
    changed = before != after
    target = doc["teacher_id"][mask]
    choice = np.where(predicted, pair[:, 0], pair[:, 1])
    return dict(n=len(pair), change_energy=float(actual @ actual),
                error_energy=float(np.sum((actual - estimate) ** 2)), flips=int(changed.sum()),
                recovered=int(np.sum(changed & (predicted == after))),
                spurious=int(np.sum(~changed & (predicted != after))),
                teacher_pair_agree=int(np.sum(predicted == choose_first(doc["teacher"][mask], pair))),
                teacher_full_match=int(np.sum(choice == target)), teacher_in_pair=int(np.sum((pair == target[:, None]).any(1))))


def candidates(doc, own, transferred):
    first, second = doc["steps"]
    estimates = {}
    for k, step in enumerate((first, second), 1):
        for name, v in (("no_update", np.zeros_like(step["total"])), ("add_same_step", step["regions"].sum(1)),
                        ("past_only", step["past"]), ("past_lagged", step["lag"]), ("true", step["total"])):
            estimates[f"{k}_{name}"] = (step, v)
    for name, v in (("one_all", first["total"]), ("same_corpus_fit", first["regions"] @ own),
                    ("cross_corpus_fit", first["regions"] @ transferred)):
        estimates[f"2_{name}"] = (second, v)
    return estimates


def summarize(records, resamples):
    result = {k: sum(r[k] for r in records) for k in records[0]}
    energy = result["change_energy"]
    result["explained"] = 1 - result["error_energy"] / energy if energy else None
    result["flip_recall"] = result["recovered"] / result["flips"] if result["flips"] else None
    energy_by_doc = np.asarray([r["change_energy"] for r in records])
    err_by_doc = np.asarray([r["error_energy"] for r in records])
    denominators = energy_by_doc[resamples].sum(1)
    valid = denominators > 0
    if np.any(valid):
        ratios = 1 - err_by_doc[resamples[valid]].sum(1) / denominators[valid]
        result["explained_doc_interval"] = np.quantile(ratios, [0.025, 0.975]).tolist()
    return result


def run(args):
    source, documents = load_documents(args.raw, args.reference)
    fitted = {c: fit([v for (corpus, _), v in documents.items() if c == corpus]) for c in CORPORA}
    report = dict(source_sha256=digest(args.raw), reference_sha256=digest(args.reference),
                  model_revision=source["revision"], wiki_revision=source["wiki_revision"],
                  wiki_test_sha256=source["wiki_test_sha256"], pg19_panel_sha256=source["pg19_panel_sha256"],
                  numpy=np.__version__, features=REGIONS, bootstrap=dict(unit="document", seed=137, draws=2000), corpora={})
    document_rows = []
    for corpus, other in (CORPORA, CORPORA[::-1]):
        own, rank = fitted[corpus]
        rows = []
        for (c, i), doc in documents.items():
            if c != corpus:
                continue
            row = dict(corpus=c, i=i, token_sha256=doc["token_sha256"], scores={}, interaction_energy={})
            for k, step in enumerate(doc["steps"], 1):
                row["interaction_energy"][k] = {s: float(step[s] @ step[s]) for s in ("near_far", "self_past")}
                row["interaction_energy"][k]["cross_twice"] = float(2 * (step["near_far"] @ step["self_past"]))
            for name, (step, estimate) in candidates(doc, own, fitted[other][0]).items():
                masks = {"all": np.ones(len(estimate), dtype=bool), "close": doc["shallow"] <= 0.5}
                row["scores"][name] = {m: compare(doc, step, estimate, mask) for m, mask in masks.items()}
            rows.append(row)
        document_rows.extend(rows)
        draws = np.random.default_rng(137).integers(len(rows), size=(2000, len(rows)))
        summary = {n: {m: summarize([r["scores"][n][m] for r in rows], draws) for m in ("all", "close")}
                   for n in rows[0]["scores"]}
        interactions = {}
        for k in (1, 2):
            parts = {s: sum(r["interaction_energy"][k][s] for r in rows) for s in ("near_far", "self_past", "cross_twice")}
            np.testing.assert_allclose(sum(parts.values()), summary[f"{k}_add_same_step"]["all"]["error_energy"], atol=1e-9)
            interactions[k] = parts
        if summary["2_same_corpus_fit"]["all"]["error_energy"] > summary["2_cross_corpus_fit"]["all"]["error_energy"] + 1e-9:
            raise ValueError("within-corpus optimum worse than transferred weights")
        report["corpora"][corpus] = dict(fitted=own.tolist(), rank=rank, trained_elsewhere=other,
                                         transferred=fitted[other][0].tolist(), methods=summary, interaction_energy=interactions)
    text = "\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in document_rows) + "\n"
    if len(text.encode()) + len(json.dumps(report, indent=2).encode()) > 512 * 1024:
        raise ValueError("evidence exceeds the protocol limit")
    with args.documents.open("x") as out:
        out.write(text)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for filename in ("raw", "reference", "documents"):
        parser.add_argument(filename, type=Path)
    print(json.dumps(run(parser.parse_args()), allow_nan=False, indent=2))
