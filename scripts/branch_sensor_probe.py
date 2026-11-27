"""Measure a second one-bit view of upcoming vocabulary-branch corrections."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from branch_odds import COUNT, Tree, actual_metrics, intervals, largest, leaves
from logit_direction import digest, read
from quantized_membership_report import vocab_rows
from sparse_score_bound import from_bits
from stable_depth_decisions import DOMAINS, keys


VOCAB = 65536
RETAIN = 192
CELLS = {"single": 4500, "dual": 67500, "sham": 67500}
NODES = np.arange(VOCAB - 1)
LEFT_RANK, _, _ = intervals(NODES, VOCAB)
HEIGHT = 16 - np.floor(np.log2(NODES + 1)).astype(int)
GEOMETRY = (5 * np.searchsorted([1, 2, 4, 8], HEIGHT) +
            np.searchsorted([1, 8, 64, 1024], LEFT_RANK, side="right"))


def bins(cuts, values):
    return np.searchsorted(cuts, values, side="right")


def features(base, source, direct, donor):
    coarse = 6 * GEOMETRY + bins([.0001, .001, .01, .1, .5], source.mass)
    coarse = 6 * coarse + bins([-2, -.5, 0, .5, 2], source.odds)
    coarse = 5 * coarse + bins([-.75, -.15, .15, .75], source.odds - base.odds)
    result = {"single": coarse}
    for name, comparison in (("dual", direct), ("sham", donor)):
        step = bins([-1.5, -.35, .35, 1.5], comparison.odds - source.odds)
        mass = bins([-.7, .7], np.log(comparison.mass / source.mass))
        result[name] = 15 * coarse + 3 * step + mass
    return result


def observations(docs, scratch, teachers):
    lookup = {(item["domain"], item["i"]): item for item in docs}
    for item in docs:
        donor = lookup[item["domain"], item["i"] ^ 1]
        donor_file = scratch / donor["file"]
        if digest(donor_file) != donor["sha256"] or len(donor["positions"]) != len(item["positions"]):
            raise ValueError("Wrong paired document")
        with np.load(donor_file, allow_pickle=False) as archive:
            donor_base, donor_direct = archive["q4_4"], archive["absolute_6"]
        for key, early, target, raw, t in vocab_rows([item], scratch, teachers):
            order = np.argsort(-early, kind="stable")
            donor_order = np.argsort(-from_bits(donor_base[t]), kind="stable")
            other = Tree(from_bits(donor_direct[t])[donor_order])
            base = Tree(early[order])
            teacher = Tree(target[order])
            source = Tree(from_bits(raw["anchor_6"][t])[order])
            direct = Tree(from_bits(raw["absolute_6"][t])[order])
            gain = np.maximum(0., teacher.against(source))
            gain[teacher.odds == source.odds] = 0.
            yield key, order, source, teacher, direct, features(base, source, direct, other), gain


def accumulate(totals, codes, source, teacher, gain):
    values = (source.left, source.right, teacher.left, teacher.right, gain)
    for name, code in codes.items():
        for field, weights in enumerate(values):
            totals[name][field] += np.bincount(code, weights=weights, minlength=CELLS[name])


def fit(totals):
    tables = {}
    for name in CELLS:
        al, ar, ql, qr, gain = totals[name]
        if name == "single":
            left, right, risk = 1., 1., gain.sum() / (al + ar).sum()
        else:
            left, right, risk = np.repeat(tables["single"], 15, axis=1)
        tables[name] = np.stack(((ql + left) / (al + 1.), (qr + right) / (ar + 1.),
                                 (gain + risk) / (al + ar + 1.))).astype(np.float32)
    return tables


def record_metrics(row, name, metrics):
    for key, val in metrics.items():
        row[name + "__" + key] = val


def apply(row, name, at, z, gain, source, teacher, order, label):
    at = np.sort(at)
    result = actual_metrics(leaves(source.lp, at, source.odds[at], z[at]), teacher.lp, order, label)
    error = abs(row["source__kl"] - gain[at].sum() - result["kl"])
    if error > 2e-10:
        raise ArithmeticError(f"Tree and word losses differ by {error}")
    row["max_chain_error"] = max(row["max_chain_error"], error)
    record_metrics(row, name, result)


def score(row, name, table, code, source, teacher, gain, order, label):
    ratio_l, ratio_r, risk = table[:, code].astype(np.float64)
    left = source.left * ratio_l
    right = source.right * ratio_r
    z = source.odds + np.log(ratio_l / ratio_r)
    dl = -np.logaddexp(0., -z) - source.log_left
    dr = -np.logaddexp(0., z) - source.log_right
    unchanged = z == source.odds
    dl[unchanged] = 0.
    dr[unchanged] = 0.
    predicted = np.maximum(0., left * dl + right * dr)
    deploy_gain = teacher.left * dl + teacher.right * dr
    same_sign = np.sign(z - source.odds) == np.sign(teacher.odds - source.odds)
    for ranking, value in (("mean", predicted), ("risk", risk * source.mass)):
        nodes = largest(value, COUNT)
        arm = name + "_" + ranking
        apply(row, arm, nodes, z, deploy_gain, source, teacher, order, label)
        apply(row, arm + "_true", nodes, teacher.odds, gain, source, teacher, order, label)
        row[arm + "__node"] = nodes.astype(np.uint16)
        if name == "dual":
            for label_key, vals in (("s", source.odds), ("u", teacher.odds), ("z", z), ("qmass", teacher.mass)):
                row[arm + "__" + label_key] = vals[nodes]
    # Teacher selects the most useful fraction of the 32 allowed edits.
    at = largest(deploy_gain, COUNT)
    at = at[deploy_gain[at] > 0.]
    apply(row, name + "_best_value", at, z, deploy_gain, source, teacher, order, label)
    signed = gain * same_sign
    at = largest(signed, COUNT)
    at = at[signed[at] > 0.]
    apply(row, name + "_best_sign", at, teacher.odds, gain, source, teacher, order, label)


def save(path, arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def main(args):
    start = perf_counter()
    manifest = args.root / "183" / "capture.jsonl"
    capture = read(manifest)
    reference = args.root / "183" / "metrics.npz"
    earlier = args.root / "205" / "positions.npz"
    if digest(reference) != capture[-1]["metrics_sha256"] or capture[-1]["positions"] != 896:
        raise ValueError("Changed reference panel")
    with np.load(reference, allow_pickle=False) as ref, np.load(earlier, allow_pickle=False) as old:
        ids = keys(ref)
        if ids != keys(old) or len(set(ids)) != 896:
            raise ValueError("Prefix order changed")
        targets, tops = ref["target"], ref["teacher_top"]
        old_values = {key: old["anchor_6_best_free__" + key] for key in ("kl", "nll", "top")}
        raw_baselines = {a + "__" + key: ref[a + "__" + key]
                         for a in ("anchor_6", "absolute_6") for key in ("kl", "nll", "top")}
    totals = {d: {a: np.zeros((5, size)) for a, size in CELLS.items()} for d in DOMAINS}
    def usage():
        return {"seconds": perf_counter() - start,
                "peak_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
    def ensure_limits():
        limits = usage()
        if limits["seconds"] > 300 or limits["peak_bytes"] > 4 * 2**30:
            raise RuntimeError(f"CPU study ceiling exceeded {limits}")
    paths = [manifest, reference, earlier, args.protocol, args.root / "206" / "preflight.json",
             Path(__file__), Path(__file__).with_name("branch_odds.py"), Path(__file__).with_name("branch_sensor_price.py")]
    cap = capture[0]
    with (args.out / "run.jsonl").open("x", buffering=1) as log:
        def emit(**data):
            print(json.dumps(data, allow_nan=False), file=log)
        emit(kind="setup", revision=cap["revision"], wiki_revision=cap["wiki_revision"],
             wiki_sha=cap["wiki_sha256"], pg_sha=cap["books_sha256"], numpy=np.__version__,
             hashes={str(p): digest(p) for p in paths}, cells=CELLS, retained=RETAIN,
             donor="article id XOR 1, same sample ordinal, donor shallow rank", training="opposite domain")
        rows = lambda: observations(capture[1:-1], args.scratch, args.teachers)
        def check(i, key, phase):
            if key != ids[i]:
                raise ValueError("Row does not match source capture")
            if i + 1 == len(ids) or key[:2] != ids[i + 1][:2]:
                emit(kind="document", phase=phase, domain=key[0], document=key[1], checked=i + 1, **usage())
                ensure_limits()
        for i, (key, _, source, teacher, _, codes, gain) in enumerate(rows()):
            accumulate(totals[key[0]], codes, source, teacher, gain)
            check(i, key, "fit")
        tables = {held: fit(totals[other]) for held, other in (DOMAINS, DOMAINS[::-1])}
        save(args.out / "tables.npz", {d + "__" + a: t for d, arms in tables.items() for a, t in arms.items()})
        records = []
        for i, (key, order, source, teacher, direct, codes, gain) in enumerate(rows()):
            label = int(targets[i])
            row = dict(domain=key[0], document=key[1], position=key[2], target=label, teacher=int(tops[i]),
                       max_chain_error=0.)
            if not np.isclose(teacher.lp[order == tops[i]][0], teacher.lp.max(), atol=1e-13, rtol=0):
                raise ValueError("Different teacher")
            for a, name, tree in (("anchor_6", "source", source), ("absolute_6", "absolute", direct)):
                m = actual_metrics(tree.lp, teacher.lp, order, label)
                if (m["top"] != raw_baselines[a + "__top"][i] or
                        any(abs(m[k] - raw_baselines[a + "__" + k][i]) > 3e-5 for k in ("kl", "nll"))):
                    raise ValueError("A one-bit endpoint differs")
                record_metrics(row, name, m)
            if abs(row["source__kl"] - gain.sum()) > 2e-10:
                raise ArithmeticError("Lost baseline branch mass")
            keep = largest(gain, RETAIN + 1)
            # Resolve equal payoffs by original node id. Store the first omitted payoff.
            keep = keep[np.argsort(-gain[keep], kind="stable")]
            row["tail"] = gain[keep[-1]]
            keep = keep[:-1]
            row["retained_node"] = keep.astype(np.uint16)
            row["retained_gain"] = gain[keep]
            row["retained_positive"] = teacher.odds[keep] > source.odds[keep]
            for name, code in codes.items():
                row["retained_" + name] = code[keep].astype(np.uint32)
                score(row, name, tables[key[0]][name], code, source, teacher, gain, order, label)
            apply(row, "free", keep[:COUNT], teacher.odds, gain, source, teacher, order, label)
            if (row["free__top"] != old_values["top"][i] or
                    any(abs(row["free__" + k] - old_values[k][i]) > 2e-10 for k in ("kl", "nll"))):
                raise ValueError("Previously independently verified free endpoint differs")
            records.append(row)
            check(i, key, "replay")
        save(args.out / "positions.npz", {k: np.stack([r[k] for r in records]) for k in records[0]})
        ensure_limits()
        emit(kind="complete", positions=len(records), max_chain_error=max(r["max_chain_error"] for r in records),
             hashes={name: digest(args.out / name) for name in ("tables.npz", "positions.npz")}, **usage())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "scratch", "teachers", "protocol", "out"):
        cli.add_argument(arg, type=Path)
    main(cli.parse_args())
