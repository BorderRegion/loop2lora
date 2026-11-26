"""Verify E127 against the original decisions and recompute its geometric and output tests."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

from logit_direction import digest, interval, read


ARMS = ("native4", "native5", "native6", "native8", "recurrence", "velocity", "projection", "complement", "neighbor")


def report(raw_path, reference_path, witnesses_path, costs_path):
    raw, reference, witnesses = map(read, (raw_path, reference_path, witnesses_path))
    if (any(v[-1]["kind"] != "complete" for v in (raw, reference, witnesses))
            or raw[0]["reference_sha256"] != digest(reference_path)
            or witnesses[0]["reference_sha256"] != digest(reference_path)):
        raise ValueError("panel lineage differs")
    def by_doc(rows, kind):
        return {(r["corpus"], r["i"]): r for r in rows if r["kind"] == kind}
    docs, old, geometry, lines = (by_doc(rows, kind) for rows, kind in (
        (raw, "document"), (reference, "document"), (raw, "geometry"), (witnesses, "document")))
    if set(docs) != set(old) or set(docs) != set(geometry) or set(docs) != set(lines):
        raise ValueError("mismatched document keys")
    arms = {(r["corpus"], r["i"], r["arm"]): r for r in raw if r["kind"] == "arm"}
    previous = {(r["corpus"], r["i"], r["arm"]): r for r in reference if r["kind"] == "arm"}
    panels = {}
    for corpus in sorted({c for c, i in docs}):
        keys = sorted(k for k in docs if k[0] == corpus)
        labels, hard = [], []
        for key in keys:
            doc, base, w = docs[key], old[key], lines[key]
            if not (doc["token_sha256"] == base["token_sha256"] == w["token_sha256"]
                    and doc["labels"] == base["labels"] and doc["seed"] == base["seed"]):
                raise ValueError("mismatched text or initial condition")
            labels.extend(doc["labels"])
            for d in (4, 5, 6, 8):
                if arms[key + (f"native{d}",)]["chosen"] != previous[key + (f"bf{d}",)]["chosen"]:
                    raise ValueError("original native prediction differs")
            four, five, eight = (arms[key + (f"native{d}",)]["chosen"] for d in (4, 5, 8))
            for one, a, b, y in zip(w["rows"], four, five, eight, strict=True):
                if one["target"][0] != y:
                    raise ValueError("reachability target differs")
                hard.append(b == y and a != y and interval(one) is None)
            g = geometry[key]
            for e, p, r in zip(g["energy"], g["projected"], g["residual_energy"], strict=True):
                if not isclose(e, p+r, rel_tol=1e-8, abs_tol=1e-8):
                    raise ValueError("orthogonal energy decomposition differs")
        def values(arm, field):
            return [x for k in keys for x in arms[k + (arm,)][field]]
        def geom(field):
            return [v for k in keys for v in geometry[k][field]]
        target, shallow = values("native8", "chosen"), values("native4", "chosen")
        scores = {}
        for arm in ARMS:
            pred = values(arm, "chosen")
            aligned = list(zip(pred, target, shallow, labels, hard, strict=True))
            scores[arm] = dict(kl=mean(values(arm, "kl")), nll=mean(values(arm, "nll")),
                teacher_top=sum(p == y for p, y, *_ in aligned), text_top=sum(p == l for p, _, _, l, _ in aligned),
                corrected=sum(p == y and a != y for p, y, a, _, _ in aligned),
                lost=sum(p != y and a == y for p, y, a, _, _ in aligned),
                old_line_hard_hits=sum(h and p == y for p, y, _, _, h in aligned))
        k4, k6 = (scores[n]["kl"] for n in ("native4", "native6"))
        for arm, v in scores.items():
            v["fraction_4_to_6_gain"] = (k4-v["kl"]) / (k4-k6)
            v["fraction_4_to_8_gain"] = 1-v["kl"]/k4
        energy = sum(geom("energy"))
        fractions = dict(projected=sum(geom("projected"))/energy, neighbor=sum(geom("neighbor_projected"))/energy,
                         predicted_r2=1-sum(geom("predicted_error"))/energy,
                         previous_increment_r2=1-sum(geom("fit_residual"))/sum(geom("previous_energy")))
        fit = geom("fitted")
        gate = scores["recurrence"]["fraction_4_to_6_gain"] >= .8 and scores["recurrence"]["teacher_top"] >= scores["native5"]["teacher_top"]
        projection_gate = (scores["projection"]["fraction_4_to_6_gain"] >= .8
                           and (scores["neighbor"]["kl"]-scores["projection"]["kl"])/k4 >= .15)
        panels[corpus] = dict(tokens=len(labels), documents=len(keys), old_line_hard=sum(hard), geometry=fractions,
            fitted_rank=dict(Counter(geom("fitted_rank"))), median_beta=median(b for b, a in fit),
            median_alpha=median(a for b, a in fit), arms=scores, qualifying_executable=gate,
            qualifying_projection=projection_gate)
    if sum(c["tokens"] for c in panels.values()) != raw[-1]["positions"]:
        raise ValueError("incomplete collection")
    budget = json.loads(costs_path.read_text())["lengths"]
    times = {n: {f"{d}_to_4": s[f"predicted_speed_{d}_to_4"] for d in (6, 8)} for n, s in budget.items()}
    return dict(inputs_sha256={p.name: digest(p) for p in (raw_path, reference_path, witnesses_path, costs_path)},
                panels=panels, zero_cost_time_fits=times, seconds=raw[-1]["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "reference", "witnesses", "costs"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.raw, a.reference, a.witnesses, a.costs), indent=2, allow_nan=False))
