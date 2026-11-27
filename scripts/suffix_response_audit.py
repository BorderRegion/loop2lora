"""Reconstruct unbounded witnesses and isolate the value of exact shortlist mass."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, xlogy

from coda_margin_dynamics import DOMAINS, collect, coarse_log_probs, metrics, scores_of, vectors
from completion_frontier import baseline_curve
from logit_direction import digest, read
from source_additivity import min_cost
from suffix_response_price import CASES, changes, move, rational_basis
from unbounded_margin_observations import bounds


def audit(args):
    old = json.loads(args.reference.read_text())
    new = json.loads(args.results.read_text())
    if (new["inputs"]["witness"] != digest(args.witness) or new["inputs"]["raw"] != digest(args.raw)
            or new["inputs"]["reference"] != digest(args.reference)
            or new["inputs"]["observations"] != digest(args.observations)):
        raise ValueError("unmatched source files")
    archive = dict(np.load(args.observations, allow_pickle=False))
    witness = dict(np.load(args.witness, allow_pickle=False))
    rows = [r for r in read(args.raw) if r["kind"] == "document"]
    out = {}
    for domain in DOMAINS:
        docs = [i for i, row in enumerate(rows) if row["corpus"] == domain]
        o = collect(archive, docs, "late")
        raw_mass = archive["late_teacher_mass"][docs].reshape(-1, 32).astype(float)
        outside = archive["late_teacher_out_mass"][docs].ravel().astype(float)
        within = raw_mass.sum(1)
        mass = within / (within + outside)
        tail = {}
        worst_error = 0.
        for case, (b, k) in CASES.items():
            base = o["z"][:, b-4, :, 0]
            delta, _, local = move(o, k, new["training_decay"])
            src = [np.ones_like(base), base, delta]
            if k == 6:
                src.extend((changes(o)[:, 0], local))
            fields = [witness[domain+"_"+case+"_"+n] for n in ("theta", "proposal", "pivot", "rescaled", "kl")]
            paid = vectors(rows, docs, f"late{b}")
            tail[b] = paid["kl"] - np.sum(xlogy(o["p"], o["p"]) - o["p"] * coarse_log_probs(base), axis=1)
            for i, (x, theta, q, piv, special, interval) in enumerate(zip(np.stack(src, axis=2), *fields, strict=True)):
                retained = list(range(x.shape[1]))
                logits = None
                if special:
                    exact, retained = rational_basis(x)
                    theta = theta[:len(retained)-1]
                    t = list(map(Fraction, theta.tolist()))
                    logits = np.array([float(sum(a*b for a, b in zip(row[1:], t, strict=True))) for row in exact])
                lo, hi, _ = bounds(x[:, retained], raw_mass[i], theta, q, piv[:len(retained)],
                                   i % 64 == 0, logits=logits)
                rebuilt = tail[b][i] + mass[i] * np.array((lo, hi))
                worst_error = max(worst_error, float(np.max(np.abs(rebuilt - interval))))
        if worst_error > 2e-10:
            raise ValueError("unbounded moment witness does not reproduce")
        score5 = o["z"][:, 1, :, 0]
        cond5 = score5 - logsumexp(score5, axis=1, keepdims=True)
        policies = {"fifth_mass": score5, "teacher_mass": cond5 + np.log(within / outside)[:, None]}
        target = vectors(rows, docs, "native8")["chosen"]
        labels = np.concatenate([rows[i]["tokens"][1:] for i in docs])
        base_names = [f"{m}{k}" for m in ("native", "late") for k in range(4, 9)] + ["native_odds", "late_odds", "cal5"]
        scores = {n: old["domains"][domain][n]["kl"] for n in base_names}
        costs = {n: old["prices"][n] / 1e9 for n in base_names}
        for b in (5, 6):
            n = f"paid{b}_temperature"
            scores[n] = new["domains"][domain][n]["kl"]
            costs[n] = costs[f"late{b}"]
        curve = baseline_curve(scores, costs)
        info = {}
        for name, odds in policies.items():
            vals = scores_of(o, odds, labels, target)
            quality = metrics(vals, target)
            equivalent = min_cost(quality["kl"], curve)
            info[name] = dict(**quality, ratio_if_free=equivalent/costs["late4"],
                              extra_GB_for_1_15=equivalent/1.15-costs["late4"],
                              document_KL=vals["kl"].reshape(-1, 64).mean(1).tolist())
            if name == "fifth_mass":
                independent = vectors(rows, docs, "late5")["kl"] + tail[4] - tail[5]
                err = float(np.max(np.abs(independent - vals["kl"])))
                if err > 2e-5:
                    raise ValueError("full-vocabulary tail exchange failed")
                info[name]["full_KL_check"] = err
        out[domain] = dict(verified=3*len(o["p"]), max_interval_error=worst_error, policies=info)
    return dict(revision=new["revision"], wiki_revision=new["wiki_revision"],
                hashes={n: digest(getattr(args, n)) for n in ("results", "witness", "protocol")}, domains=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "observations", "reference", "results", "witness", "protocol"):
        parser.add_argument(field, type=Path)
    print(json.dumps(audit(parser.parse_args()), separators=(",", ":"), allow_nan=False))
