"""Audit depth corrections against two independent eight-loop predictions on matched prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest


DOMAINS = ("wiki_test", "pg19")


def keys(rows):
    return list(zip(rows["domain"].tolist(), rows["document"].tolist(), rows["position"].tolist(), strict=True))


def align(source, requested):
    ids = keys(source)
    index = {k: i for i, k in enumerate(ids)}
    if len(index) != len(ids) or len(set(requested)) != len(requested):
        raise ValueError("Nonunique prefix identity")
    return np.array([index[k] for k in requested])


def paired_net(changes, docs):
    groups = np.unique(docs)
    values = np.array([[changes[docs == i].sum(), (docs == i).sum()] for i in groups])
    rng = np.random.default_rng(192011)
    totals = values[rng.integers(len(groups), size=(4096, len(groups)))].sum(axis=1)
    return np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist()


def corrections(top, base, teacher, independent, target, docs):
    stable = teacher == independent
    hit = top == teacher
    repaired = (base != teacher) & hit
    harmed = (base == teacher) & ~hit
    change = (stable & repaired).astype(int) - (stable & harmed)
    return dict(matches=int(hit.sum()), independent_matches=int((top == independent).sum()),
                text_matches=int((top == target).sum()), stable_repaired=int((stable & repaired).sum()),
                stable_harmed=int((stable & harmed).sum()), other_repaired=int((~stable & repaired).sum()),
                other_harmed=int((~stable & harmed).sum()), stable_net_per_all_ci95=paired_net(change, docs))


def verify(path, summary):
    if json.loads(summary.read_text())["hashes"][str(path)] != digest(path):
        raise ValueError(f"Revised upstream evidence in {path}")


def main(args):
    paths = (args.ordinary, args.branches, args.seeds)
    for p in paths:
        verify(p, p.parent / "summary.json")
    results = {}
    with (np.load(args.ordinary, allow_pickle=False) as quant,
          np.load(args.branches, allow_pickle=False) as signal, np.load(args.seeds, allow_pickle=False) as seeds):
        ids = keys(quant)
        si, bi = align(seeds, ids), align(signal, ids)
        out = {k: quant[k] for k in ("domain", "document", "position", "target", "teacher_top")}
        out["ind_teacher"] = seeds["ind_teacher"][si]
        out["base"] = quant["merged_q4_phase__top"]
        order = signal["ids"][bi, :8]
        teacher, base, other = out["teacher_top"], out["base"], out["ind_teacher"]
        for a, b in ((teacher, seeds["teacher"][si]), (teacher, signal["teacher"][bi]),
                     (base, seeds["original_shallow"][si]), (base, order[:, 0]),
                     (out["target"], signal["target"][bi]), (out["target"], seeds["target"][si])):
            np.testing.assert_array_equal(a, b)
        hits = order == teacher[:, None]
        out["rank_if_top8"] = np.where(hits.any(1), hits.argmax(1) + 1, 0).astype(np.int8)
        arms = {k[:-5]: quant[k] for k in quant if k.endswith("__top")}
        arms["branch_aligned"] = signal["aligned__top"][bi]
        out.update({k: v for k, v in arms.items()})
        ordinary_hits = np.column_stack([arms[f"q4_{t}"] == teacher for t in range(4, 9)])
        first = np.where(ordinary_hits.any(1), ordinary_hits.argmax(1) + 4, 0)
        suffix = np.logical_and.accumulate(ordinary_hits[:, ::-1], axis=1)[:, ::-1]
        out["ordinary_first_hit"] = first.astype(np.int8)
        out["ordinary_first_sustained_through8"] = np.where(suffix.any(1), suffix.argmax(1) + 4, 0).astype(np.int8)
        for domain in DOMAINS:
            m = out["domain"] == domain
            docs = out["document"][m]
            stable = teacher == other
            stable_error = m & stable & (base != teacher)
            q4_error = m & stable & ~ordinary_hits[:, 0]
            rank = out["rank_if_top8"]
            stats = {arm: corrections(top[m], base[m], teacher[m], other[m], out["target"][m], docs)
                     for arm, top in arms.items()}
            path = {str(t): int((q4_error & (first == t)).sum()) for t in range(5, 9)}
            results[domain] = dict(total=int(m.sum()), stable=int((m & stable).sum()),
                stable_shallow_errors=int(stable_error.sum()), stable_error_rank2=int((stable_error & (rank == 2)).sum()),
                stable_error_rank3_to8=int((stable_error & (rank >= 3)).sum()),
                stable_error_outside8=int((stable_error & (rank == 0)).sum()), policies=stats,
                ordinary4_stable_errors=int(q4_error.sum()), ordinary_first_repairs=path,
                ordinary_not_repaired=int((q4_error & (first == 0)).sum()),
                ordinary_repaired_then_ever_lost=int((q4_error & (first > 0) &
                    (out["ordinary_first_sustained_through8"] != first)).sum()),
                ordinary_repaired_but_wrong_at8=int((q4_error & (first > 0) & ~ordinary_hits[:, -1]).sum()))
        with args.rows.open("xb") as f:
            np.savez_compressed(f, **out)
    hashes = {str(p): digest(p) for p in (*paths, args.protocol, args.rows, Path(__file__))}
    print(json.dumps(dict(domains=results, hashes=hashes), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ordinary", "branches", "seeds", "protocol", "rows"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
