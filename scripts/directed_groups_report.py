"""Compare E118's own-path outputs and a common reference for local group sensitivity."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from candidate_margins_report import read


def summarize(raw, ref):
    rows, source = read(raw), read(ref)
    if (rows[-1]["kind"] != "complete" or rows[0]["reference"] != source[0]
            or rows[0]["inputs"][ref.name] != hashlib.sha256(ref.read_bytes()).hexdigest()):
        raise ValueError("incomplete scan or source mismatch")
    docs = {(r["corpus"], r["i"]): r for r in source if r["kind"] == "document"}
    current = {(r["corpus"], r["i"]): r for r in rows if r["kind"] == "document"}
    margins = {(r["corpus"], r["i"]): r["margin"] for r in source
               if r["kind"] == "geometry" and r["source"] == "q4"}
    if current.keys() != docs.keys() or len(docs) != rows[-1]["documents"] or any(
            (d["seed"], d["token_sha256"]) != (current[k]["seed"], current[k]["token_sha256"])
            for k, d in docs.items()):
        raise ValueError("document identities differ")
    arms = {(r["corpus"], r["i"], r["arm"]): r for r in rows if r["kind"] == "arm"}
    modes = rows[0]["modes"]
    names = ["q4", "q5", "bf8", "replay"] + modes
    if len(arms) != len(docs) * len(names):
        raise ValueError("incomplete arms")
    corpora = {}
    for corpus in sorted({k[0] for k in docs}):
        keys = sorted(k for k in docs if k[0] == corpus)
        def series(name, field):
            return [v for k in keys for v in arms[k + (name,)][field]]
        near = [g <= .5 for k in keys for g in margins[k]]
        shallow, fifth, teacher = (series(name, "chosen") for name in ("q4", "q5", "bf8"))
        shortlist = series("q5", "shortlist_winner")
        labels = [v for k in keys for v in docs[k]["labels"]]
        scores = {}
        for name in names:
            docrows = [arms[k + (name,)] for k in keys]
            choices = series(name, "chosen")
            narrow = series(name, "shortlist_winner")
            corrected = broken = repair_overlap = narrow_hits = 0
            for n, q4, q5, y, a, b, target in zip(near, shallow, fifth, teacher, choices, narrow, shortlist, strict=True):
                if n:
                    corrected += q4 != y and a == y
                    broken += q4 == y and a != y
                    repair_overlap += q4 != y and q5 == y and a == y
                    narrow_hits += b == target
            score = dict(kl=mean(r["kl"] for r in docrows), nll=mean(r["nll"] for r in docrows),
                         top1_to_bf8=mean(a == b for a, b in zip(choices, teacher, strict=True)),
                         matches_text=sum(a == b for a, b in zip(choices, labels, strict=True)),
                         near_corrected=corrected, near_broken=broken, near_net=corrected-broken,
                         near_q5_repair_overlap=repair_overlap, near_shortlist_match_q5=narrow_hits / sum(near))
            if name in modes:
                data = [r["coverage"] for r in docrows]
                if any(len(d) != 4 for d in data):
                    raise ValueError("wrong physical extent of sensitivity data")
                selected = sum(layer[0] for d in data for layer in d)
                total = sum(layer[1] for d in data for layer in d)
                score[rows[0].get("coverage_metric", "local_abs_fraction")] = selected / total
            scores[name] = score
        for name, score in scores.items():
            score["near_fraction"] = score["near_net"] / scores["q5"]["near_net"]
            score["kl_fraction"] = (scores["q4"]["kl"]-score["kl"]) / (scores["q4"]["kl"]-scores["q5"]["kl"])
        if "pair_group" in modes and any(
                scores["pair_group"]["local_abs_fraction"] + 1e-6 < scores[n]["local_abs_fraction"]
                for n in modes if n != "pair_neuron"):
            raise ValueError("group optimum below a matched mask")
        corpora[corpus] = {"n": len(shallow), "near": sum(near), "scores": scores}
    passed = [n for n in modes if all(c["scores"][n]["near_fraction"] >= .8 and
                                      c["scores"][n]["kl_fraction"] >= .8 for c in corpora.values())]
    return dict(setup=rows[0], complete=rows[-1], corpora=corpora, passing=passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("ref", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.raw, args.ref), indent=2, allow_nan=False))
