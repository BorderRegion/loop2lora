"""Audit per-prefix dense interpolation, conditional KL, and matched-depth controls."""

import argparse
import json
from pathlib import Path
from statistics import mean

from logit_direction import digest, read
from observed_successors_report import interval


def report(path, reference, costs):
    rows, old = read(path), read(reference)
    if rows[-1].get("positions") != 896 or rows[0]["reference_sha256"] != digest(reference):
        raise ValueError("wrong source or incomplete run")
    previously = {(r["corpus"],r["i"],r["t"]): r for r in old if r["kind"] == "position"}
    domains = {}
    for corpus in ("wiki_test", "pg19"):
        samples = [r for r in rows if r.get("corpus") == corpus]
        ids = sorted({r["i"] for r in samples})
        for r in samples:
            p = previously.pop((corpus, r["i"], r["t"]))
            if (p["target"] != r["target"] or p["native"]["native8"]["chosen"] != r["teacher"]
                    or abs(p["sizes"]["32"]["methods"]["current"]["kl"]-r["arms"]["exact_patch"]["kl"]) > 2e-6):
                raise ValueError("reference position differs")
            for name in ("exact_patch", "joint_exact_candidates", "privileged_exact_candidates"):
                if abs(r["arms"][name]["kl"]-r["arms"][name]["tail_kl"]) > 1e-8:
                    raise ValueError("head restoration failed")
        methods = {}
        for name in list(samples[0]["arms"]) + list(samples[0]["native"]):
            metrics = [(r["arms"] | r["native"])[name] for r in samples]
            methods[name] = {k:mean(v[k] for v in metrics) for k in metrics[0] if k != "chosen"}
            methods[name]["teacher_matches"] = sum(v["chosen"] == r["teacher"] for v,r in zip(metrics,samples,strict=True))
        comparisons = {}
        for a,b in (("privileged_exact_candidates","exact_patch"), ("privileged_exact_candidates","native6"),
                    ("joint","current"), ("joint","shuffled_drift"), ("joint","native4")):
            diff = [mean((r["arms"]|r["native"])[a]["kl"]-(r["arms"]|r["native"])[b]["kl"]
                         for r in samples if r["i"]==i) for i in ids]
            comparisons[a + "_minus_" + b] = dict(mean=mean(diff), doc_interval=interval(diff))
        ntrain = 896-len(samples)
        domains[corpus] = dict(n=len(samples), documents=len(ids), calibration=ntrain, methods=methods,
            paired_kl=comparisons, bf16_dense_dictionary_bytes=ntrain*65536*2,
            two_observation_tables_bytes_per_position=2*ntrain*32*2,
            oracle_tail_gain=1-methods["privileged_exact_candidates"]["kl"]/methods["exact_patch"]["kl"])
    if previously:
        raise ValueError("missing observations")
    book = json.loads(costs.read_text())["cost_bytes"]
    return dict(revision=rows[0]["revision"], wiki_revision=rows[0]["wiki_revision"],
                positions_sha256=digest(path), costs_sha256=digest(costs), seconds=rows[-1]["seconds"],
                native4_bytes=book["native4"], native5_bytes=book["native5"],
                native5_over_native4=book["native5"]/book["native4"],
                headroom_vs_five_at_1_15=book["native5"]/1.15-book["native4"], corpora=domains)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("path","reference","costs"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
