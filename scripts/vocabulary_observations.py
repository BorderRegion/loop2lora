"""Cross-corpus reconstruction of a dense depth response from candidate-indexed observations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from logit_direction import digest, read
from sparse_score_bound import largest


OBSERVATIONS = ("current", "drift", "joint", "shuffled_drift", "privileged")
RIDGE = 0.2
K = 32


def load(path, reference, scratch):
    panel, prior = read(path), read(reference)
    if panel[-1]["positions"] != 896 or prior[0]["capture_sha256"] != digest(path):
        raise ValueError("unmatched capture")
    positions = {(r["corpus"], r["i"], r["t"]): r for r in prior if r["kind"] == "position"}
    result = {}
    for corpus in ("wiki_test", "pg19"):
        docs = [r for r in panel if r.get("corpus") == corpus]
        shape = (sum(len(doc["positions"]) for doc in docs), 65536)
        data = {name: np.empty(shape, np.float32) for name in ("current", "drift", "target")}
        data["raw_four"] = np.empty(shape, np.uint16)
        data["raw_eight"] = np.empty(shape, np.uint16)
        data["meta"], permutation = [], []
        start = 0
        for doc in docs:
            archive = scratch / doc["file"]
            if digest(archive) != doc["file_sha256"]:
                raise ValueError(f"score archive differs: {doc['file']}")
            with np.load(archive, allow_pickle=False) as pack:
                bits = pack["bits"]
            if bits.shape != (len(doc["positions"]), 3, 65536) or bits.dtype != np.uint16:
                raise ValueError("unexpected score shape")
            logits = (bits.astype(np.uint32) << 16).view(np.float32)
            lp = logits - logsumexp(logits.astype(np.float64), axis=2, keepdims=True)
            stop = start + len(bits)
            data["current"][start:stop] = lp[:, 1]
            data["drift"][start:stop] = lp[:, 1] - lp[:, 0]
            data["target"][start:stop] = lp[:, 2] - lp[:, 1]
            data["raw_four"][start:stop] = bits[:, 1]
            data["raw_eight"][start:stop] = bits[:, 2]
            permutation.extend(np.roll(np.arange(start, stop), len(bits) // 2))
            data["meta"].extend(positions[corpus, doc["i"], t] for t in doc["positions"])
            start = stop
        data["permutation"] = np.asarray(permutation)
        result[corpus] = data
    return panel[0], result


def sample_weights(columns, observation):
    center = columns.mean(axis=0)
    scale = np.maximum(columns.std(axis=0), 1e-5)
    x = (columns - center) / scale
    gram = x.T @ x
    gram.flat[::gram.shape[0] + 1] += len(x) * RIDGE
    return x @ np.linalg.solve(gram, (observation - center) / scale)


def observed_weights(train, test):
    n, m = len(test["meta"]), len(train["meta"])
    weights = {key: np.empty((n, m), dtype=np.float32) for key in OBSERVATIONS}
    selected = []
    for i in range(n):
        ids = largest(test["current"][i], K)
        selected.append(ids)
        a, b, y = (np.asarray(train[k][:, ids], dtype=np.float64) for k in ("current", "drift", "target"))
        ca, cb, cy = (np.asarray(test[k][i, ids], dtype=np.float64) for k in ("current", "drift", "target"))
        joint_obs = np.concatenate([ca, cb])
        weights["current"][i] = sample_weights(a, ca)
        weights["drift"][i] = sample_weights(b, cb)
        weights["joint"][i] = sample_weights(np.column_stack([a, b]), joint_obs)
        weights["shuffled_drift"][i] = sample_weights(np.column_stack([a, b[train["permutation"]]]), joint_obs)
        weights["privileged"][i] = sample_weights(y, cy)
    return weights, selected


def metrics(raw, lp, p, mask, ids, gold):
    pred = raw - logsumexp(raw)
    mass = p[mask].sum()
    predicted_tail_logmass = logsumexp(pred[mask])
    tail = p[mask] @ (lp[mask] - pred[mask]) + mass * (predicted_tail_logmass - np.log(mass))
    parts = p[ids] @ (lp[ids] - pred[ids]) + mass * (np.log(mass) - predicted_tail_logmass)
    total = float(p @ (lp - pred))
    if abs(total - parts - tail) > 5e-9:
        raise ValueError("conditional KL did not add to total")
    return dict(kl=total, tail_kl=float(tail), nll=-float(pred[gold]), chosen=int(pred.argmax()))


def exact_candidates(raw, lp, mask, ids):
    result = raw.copy()
    result[ids] = lp[ids]
    result[mask] += logsumexp(lp[mask]) - logsumexp(result[mask])
    return result


def run(args):
    started = perf_counter()
    setup, panels = load(args.capture, args.reference, args.scratch)
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=setup["revision"], wiki_revision=setup["wiki_revision"],
             wiki_test_sha256=setup["wiki_test_sha256"], pg19_panel_sha256=setup["pg19_panel_sha256"],
             capture_sha256=digest(args.capture), reference_sha256=digest(args.reference),
             k=K, ridge=RIDGE, numpy=np.__version__)
        for corpus, training in (("wiki_test", "pg19"), ("pg19", "wiki_test")):
            train, test = panels[training], panels[corpus]
            weights, selected = observed_weights(train, test)
            y_mean = train["target"].mean(axis=0, dtype=np.float64).astype(np.float32)
            basis = train["target"] - y_mean
            for start in range(0, len(selected), 16):
                stop = min(len(selected), start + 16)
                predictions = {name: w[start:stop] @ basis + y_mean for name, w in weights.items()}
                for j in range(start, stop):
                    meta, ids = test["meta"][j], selected[j]
                    q, lp = ((test[key][j].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                             for key in ("raw_four", "raw_eight"))
                    q -= logsumexp(q)
                    lp -= logsumexp(lp)
                    p = np.exp(lp)
                    mask = np.ones(len(q), dtype=bool)
                    mask[ids] = False
                    candidates = dict(native4=q, mean=q + y_mean, exact_patch=exact_candidates(q, lp, mask, ids))
                    for name, correction in predictions.items():
                        raw = q + correction[j - start]
                        candidates[name] = raw
                        if name in ("joint", "privileged"):
                            candidates[name + "_exact_candidates"] = exact_candidates(raw, lp, mask, ids)
                    arms = {name: metrics(raw, lp, p, mask, ids, meta["target"]) for name, raw in candidates.items()}
                    previous = meta["sizes"][str(K)]["methods"]["current"]
                    if (abs(arms["native4"]["kl"] - meta["native"]["native4"]["kl"]) > 1e-5
                        or abs(arms["exact_patch"]["kl"] - previous["kl"]) > 2e-6
                        or arms["exact_patch"]["chosen"] != previous["chosen"]
                        or arms["native4"]["chosen"] != meta["native"]["native4"]["chosen"]
                        or int(lp.argmax()) != meta["native"]["native8"]["chosen"]):
                        raise ValueError("native or candidate-only reference changed")
                    emit(kind="position", corpus=corpus, training=training, i=meta["i"], t=meta["t"],
                         target=meta["target"], teacher=meta["native"]["native8"]["chosen"], arms=arms,
                         native={name: meta["native"][name] for name in ("native5", "native6")})
            print(f"{corpus}: {len(selected)} positions from {len(train['meta'])} independent calibration rows", flush=True)
        if file.tell() > 3 * 2**20:
            raise ValueError("evidence budget exceeded")
        emit(kind="complete", positions=896, seconds=perf_counter() - started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("capture", "reference", "scratch", "output"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
