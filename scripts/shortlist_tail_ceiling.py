"""Price perfect correction of a fixed shallow shortlist before collecting any new states."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from logit_direction import digest
from source_additivity import min_cost
from shared_log_odds import log_probs
from completion_frontier import BASE, baseline_curve


def top_ids(values, count):
    cutoff = np.partition(values, -count)[-count]
    ids = np.flatnonzero(values >= cutoff)
    return ids[np.lexsort((ids, -values[ids]))[:count]]


def calculate(args):
    manifest = json.loads(args.manifest.read_text())
    prior = json.loads(args.prior.read_text())
    price = json.loads(args.costs.read_text())["matrix_bytes"]
    prices = {k: v / 1e9 for k, v in price.items()}
    if digest(args.bits) != manifest["scratch_sha256"] or prior["revision"] != manifest["revision"]:
        raise ValueError("original score archive differs")
    bits = np.load(args.bits, mmap_mode="r", allow_pickle=False)
    docs = []
    for doc in manifest["documents"]:
        if doc["corpus"] == "train":
            continue
        losses = {k: [] for k in (0, 8, 32)}
        for row in bits[doc["offset"]:doc["offset"] + len(doc["inputs"]) - 1]:
            shallow, teacher = log_probs(row)
            p = np.exp(teacher)
            joint = p * (teacher - shallow)
            losses[0].append(float(joint.sum()))
            order = top_ids(shallow, 32)
            for k in (8, 32):
                mask = np.ones(len(shallow), dtype=bool)
                mask[order[:k]] = False
                a, b = logsumexp(teacher[mask]), logsumexp(shallow[mask])
                tail = joint[mask].sum() - np.exp(a) * (a - b)
                if tail < -1e-10:
                    raise ValueError("negative conditional tail divergence")
                losses[k].append(float(tail))
        docs.append(dict(corpus=doc["corpus"], index=doc["i"], kl=losses))
    domains = {}
    for corpus in ("wiki_test", "pg19"):
        rows = [d for d in docs if d["corpus"] == corpus]
        scores = prior["corpora"][corpus]["scores"]
        baseline = baseline_curve({n: scores[n]["kl"] for n in BASE}, prices)
        metrics = {}
        for k in (0, 8, 32):
            loss = float(np.mean([x for d in rows for x in d["kl"][k]]))
            if not k and abs(loss - scores["raw4"]["kl"]) > 2e-5:
                raise ValueError("shallow KL does not match the native record")
            metrics[k] = dict(kl=loss, max_equal_kl_ratio=min_cost(loss, baseline) / prices["raw4"])
        domains[corpus] = metrics
    return dict(revision=manifest["revision"], wiki_revision=manifest["wiki_revision"],
                input_hashes={n: digest(getattr(args, n)) for n in ("manifest", "prior", "costs", "protocol")},
                bits_sha256=manifest["scratch_sha256"], domains=domains, documents=docs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("bits", "manifest", "prior", "costs", "protocol"):
        parser.add_argument(field, type=Path)
    print(json.dumps(calculate(parser.parse_args()), separators=(",", ":"), allow_nan=False))
