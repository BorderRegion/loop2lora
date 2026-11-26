"""Compress native score lines, solve two-parameter decisions and check dense certificates."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import lcm
from pathlib import Path
from time import perf_counter

import numpy as np

from logit_direction import digest, integer_scores, interval, read
from logit_plane import audit, constraints, outside_envelope, plane


ARMS = ("current", "past", "reversed")


def native_metadata(reference):
    rows = read(reference)
    return {(r["corpus"], r["i"], r["arm"]): r["chosen"] for r in rows
            if r["kind"] == "arm" and r["arm"] in ("bf4", "bf5", "bf6", "bf8")}


def capture_data(args):
    capture = read(args.capture)
    if (capture[-1]["kind"] != "complete" or capture[-1]["positions"] != 3584
            or tuple(capture[0]["arms"]) != ARMS or capture[0]["reference_sha256"] != digest(args.reference)
            or capture[-1]["observations_sha256"] != digest(args.observations)):
        raise ValueError("different directions or native reference")
    data = np.load(args.observations)
    if data["scores"].shape != (3584, 3, 32) or data["ids"].shape != (3584, 32):
        raise ValueError("unexpected direction shape")
    return capture, data["ids"], data["scores"]


def dense_docs(args, capture):
    import torch
    torch.set_num_threads(2)
    native = read(args.native)
    if capture[0]["capture_sha256"] != digest(args.native):
        raise ValueError("different score bank")
    lookup = {(r["corpus"], r["i"]): r for r in native if r["kind"] == "document"}
    for doc in (r for r in capture if r["kind"] == "document"):
        key = doc["corpus"], doc["i"]
        record = lookup[key]
        path = args.scratch / record["scratch_name"]
        if digest(path) != record["score_sha256"] or doc["token_sha256"] != record["token_sha256"]:
            raise ValueError("changed full vocabulary or token identity")
        early = torch.load(path, weights_only=True, map_location="cpu")
        yield key, early[3].float().numpy(), early[4].float().numpy()


def pack(args):
    start = perf_counter()
    capture, candidates, scores = capture_data(args)
    native = native_metadata(args.reference)
    words, before, after, offsets = [], [], [], [0]
    checked = 0
    for key, old_doc, now_doc in dense_docs(args, capture):
        for old, now, target in zip(old_doc, now_doc, native[key + ("bf8",)], strict=True):
            index = len(offsets) - 1
            top = candidates[index].astype(int)
            threshold = now[top[-1]]
            above = np.flatnonzero(now > threshold)
            ties = np.flatnonzero(now == threshold)[:len(top) - len(above)]
            if not np.array_equal(np.sort(top), np.sort(np.r_[above, ties])):
                raise ValueError("different shallow candidate set")
            outside = outside_envelope(old, now, top)
            subset = list(map(int, top)) + outside
            if target not in subset:
                subset.append(target)
            ids = np.asarray(subset, dtype=int)
            # Check two step pairs per position and rotate the second readout.
            for arm, a, b in ((0, 1, 1), (index % 3, -1, -2)):
                full = now.astype(np.float64) + a * (now.astype(np.float64) - old)
                full[top] += b * scores[index, arm]
                reduced_winner = ids[full[ids] == full[ids].max()].min()
                if reduced_winner != full.argmax():
                    raise ValueError("sparse-logit envelope dropped a winning word")
                checked += 1
            words.append(ids.astype(np.uint16))
            before.append(old[ids])
            after.append(now[ids])
            offsets.append(offsets[-1] + len(ids))
    with args.envelopes.open("xb") as f:
        np.savez_compressed(f, offsets=np.asarray(offsets, dtype=np.int32), words=np.concatenate(words),
                            old=np.concatenate(before), now=np.concatenate(after))
    if len(offsets) != 3585:
        raise ValueError("incomplete compact vocabulary")
    return dict(capture_sha256=digest(args.capture), observations_sha256=digest(args.observations),
                envelopes_sha256=digest(args.envelopes), compact_rows=offsets[-1],
                max_rows_per_position=int(np.diff(offsets).max()), direct_checks=checked, seconds=perf_counter() - start)


def solve(args):
    capture, nominated, scores = capture_data(args)
    packing = json.loads(args.packing.read_text())
    if packing["envelopes_sha256"] != digest(args.envelopes) or packing["capture_sha256"] != digest(args.capture):
        raise ValueError("unverified reduced vocabulary")
    with np.load(args.envelopes) as data:
        offsets, vocabulary, previous, current = (data[k] for k in ("offsets", "words", "old", "now"))
    prior = { (r["corpus"], r["i"]): r for r in read(args.witnesses) if r["kind"] == "document" }
    native = native_metadata(args.reference)
    totals = defaultdict(Counter)
    start = perf_counter()
    index = 0
    with args.proofs.open("x", buffering=1) as out:
        for doc in (r for r in capture if r["kind"] == "document"):
            key = doc["corpus"], doc["i"]
            previous_doc = prior[key]
            if doc["token_sha256"] != previous_doc["token_sha256"]:
                raise ValueError("different one-dimensional audit")
            doc_counts = Counter()
            records = []
            for t, witness in enumerate(previous_doc["rows"]):
                sl = slice(offsets[index], offsets[index + 1])
                words, old, now = vocabulary[sl], previous[sl], current[sl]
                if not np.array_equal(words[:32], nominated[index]):
                    raise ValueError("candidate order differs")
                target = native[key + ("bf8",)][t]
                four, five, six = (native[key + (f"bf{d}",)][t] for d in (4, 5, 6))
                fit = interval(witness)
                g = np.zeros(len(words))
                base_rows = constraints(words, old, now, g, target)
                base_point, base_proof = plane(base_rows)
                audit(base_rows, base_point, base_proof)
                if (base_point is None) != (fit is None) or witness["target"][0] != target:
                    raise ValueError("one-dimensional reachability drift")
                repair = four != target and five == target
                doc_counts.update({"positions": 1, "native4": four == target, "native5": five == target,
                                   "native6": six == target, "one_direction": fit is not None,
                                   "unreachable_repairs": repair and fit is None, "repairs": repair})
                y = int(np.flatnonzero(words == target).item())
                shallow = int(np.flatnonzero(words == four).item())
                results = {}
                for arm, name in enumerate(ARMS):
                    g[:32] = scores[index, arm]
                    if repair:
                        sign = int(np.sign(g[y] - g[shallow]))
                        doc_counts[f"{name}_sign_{sign}"] += 1
                    if fit is not None:
                        continue
                    rows = constraints(words, old, now, g, target)
                    point, proof = plane(rows)
                    audit(rows, point, proof)
                    hit = point is not None
                    doc_counts[f"{name}_added"] += hit
                    doc_counts[f"{name}_added_repairs"] += hit and repair
                    results[name] = {"point": list(map(str, point))} if hit else {"certificate": proof}
                if results:
                    if repair:
                        for control in ARMS[1:]:
                            pair = int("point" in results["current"]) * 2 + int("point" in results[control])
                            doc_counts[f"paired_{control}_{pair}"] += 1
                    records.append(dict(t=t, target=target, repair=repair, results=results))
                index += 1
            totals[key[0]].update(doc_counts)
            out.write(json.dumps(dict(corpus=key[0], i=key[1], token_sha256=doc["token_sha256"],
                                      counts=doc_counts, cases=records), separators=(",", ":")) + "\n")
    corpora = {}
    for corpus, c in totals.items():
        added = c["current_added_repairs"]
        strongest = max(c[k + "_added_repairs"] for k in ARMS[1:])
        oracle = c["one_direction"] + c["current_added"]
        corpora[corpus] = dict(counts=c, oracle={k: c["one_direction"] + c[k + "_added"] for k in ARMS},
                               passed=(4 * added >= c["unreachable_repairs"]
                                       and 10 * (added - strongest) >= c["unreachable_repairs"]
                                       and 20 * (oracle - c["native6"]) >= c["positions"]))
    d, head, pre, core = 5280, 2273525760, 1581465600, 3274444800
    extra = 8 * d**2 + 2 * d * 32 + 4 * d * 16
    return dict(corpora=corpora, passed=all(v["passed"] for v in corpora.values()),
                inputs_sha256={p.name: digest(p) for p in (args.capture, args.envelopes, args.packing,
                                                           args.observations, args.witnesses, args.reference)},
                proofs_sha256=digest(args.proofs), seconds=perf_counter() - start,
                budget=dict(extra_bytes=extra, ratio_vs_six=(pre + 6 * core + head) / (pre + 4 * core + 2 * head + extra)))


def verify(args):
    start = perf_counter()
    capture, candidates, scores = capture_data(args)
    proofs = {(d["corpus"], d["i"]): d for d in read(args.proofs)}
    points = contradictions = index = wide = 0
    for key, old_doc, now_doc in dense_docs(args, capture):
        for case in proofs[key]["cases"]:
            t, target = case["t"], case["target"]
            old, now, top = old_doc[t], now_doc[t], candidates[index + t]
            for arm, name in enumerate(ARMS):
                item = case["results"][name]
                g = scores[index + t, arm]
                if "certificate" in item:
                    proof = item["certificate"]
                    words = np.array([word for word, _ in proof] + [target])
                    local_g = dict(zip(top, g))
                    rows = constraints(words, old[words], now[words], [local_g.get(i, 0) for i in words], target)
                    audit(rows, None, proof)
                    contradictions += 1
                    continue
                a, b = map(Fraction, item["point"])
                den = lcm(a.denominator, b.denominator)
                ax, by = int(a * den), int(b * den)
                prev, end = integer_scores(np.r_[old, g], np.r_[now, np.zeros(len(top))])
                n = len(now)
                absolute = int(max(np.abs(prev).max(), np.abs(end).max()))
                if absolute * (den + 2 * abs(ax) + abs(by)) >= 2**62:
                    prev, end = prev.astype(object), end.astype(object)
                    wide += 1
                full = end[:n] * den + (end[:n] - prev[:n]) * ax
                full[top] += prev[n:] * by
                if int(full.argmax()) != target:
                    raise ValueError("rational witness fails on original native vocabulary")
                points += 1
        index += len(old_doc)
    if points + contradictions != 3 * (3584 - 1280 - 1623):
        raise ValueError("did not audit all newly tested reachability decisions")
    return dict(feasible_points_against_full_vocabulary=points, wide_integer_argmax=wide,
                infeasible_exact_certificates=contradictions, proofs_sha256=digest(args.proofs),
                seconds=perf_counter() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name, remainder in (("pack", ("native", "scratch", "envelopes")),
                            ("solve", ("witnesses", "envelopes", "packing", "proofs")),
                            ("verify", ("native", "scratch", "proofs"))):
        cmd = sub.add_parser(name)
        for field in ("reference", "capture", "observations", *remainder):
            cmd.add_argument(field, type=Path)
    args = p.parse_args()
    result = {"pack": pack, "solve": solve, "verify": verify}[args.action](args)
    print(json.dumps(result, allow_nan=False, indent=2))
