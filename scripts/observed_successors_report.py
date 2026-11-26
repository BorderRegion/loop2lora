"""Summarize causal successor oracles and verify independent controls and nesting."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

from logit_direction import digest, read


def interval(values):
    rng = Random(139)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [samples[49], samples[1949]]


def report(raw, reference, old):
    rows = read(raw)
    prior = read(reference)
    shortlist = read(old)
    if (rows[-1].get("positions") != 3584 or rows[0]["reference_sha256"] != digest(reference)
            or rows[0]["revision"] != shortlist[0]["model_revision"]):
        raise ValueError("incomplete or mismatched files")
    known = {(r["corpus"], r["i"], r["arm"]): r for r in prior if r["kind"] == "arm" and r["arm"].startswith("native")}
    identity = {(r["corpus"], r["i"]): r["token_sha256"] for r in prior if r["kind"] == "document"}
    previous = {(r["corpus"], r["i"]): r["kl"] for r in shortlist if r["kind"] == "article" and r["arm"] == "native_oracle8"}
    docs = {(r["corpus"], r["i"]): r for r in rows if r["kind"] == "document"}
    if set(docs) != set(identity) or len(docs) != len(rows) - 2:
        raise ValueError("missing or repeated documents")
    for key, doc in docs.items():
        arms = doc["arms"]
        if identity[key] != doc["token_sha256"]:
            raise ValueError("source identity mismatch")
        for n in (4, 5, 6, 8):
            arm = f"native{n}"
            if known[(*key, arm)]["chosen"] != arms[arm]["chosen"]:
                raise ValueError("changed native choices")
        for arm, block in arms.items():
            for field in ("kl", "nll", "chosen"):
                if len(block[field]) != len(arms["native4"][field]):
                    raise ValueError("incomplete prediction vector")
            if min(block["kl"]) < -1e-5:
                raise ValueError("negative KL")
            if not arm.startswith("native") and arm != "lex_current8":
                if abs(block["kl"][0] - arms["native4"]["kl"][0]) > 1e-5:
                    raise ValueError("first position used future feedback")
        for rich, poorer in [("lex_signed", "lex_actual"), ("lex_past8", "lex_signed"),
                             ("joint_soft", "lex_signed"), ("joint_soft", "soft"),
                             ("joint_true_history", "lex_signed"), ("joint_true_history", "true_history")]:
            if max(a-b for a, b in zip(arms[rich]["kl"], arms[poorer]["kl"])) > .00021:
                raise ValueError(f"nested minima differ at {(key, rich, poorer)}")
    summary = {}
    for corpus in ("wiki_test", "pg19"):
        subset = [r for (c, _), r in docs.items() if c == corpus]
        teacher_ids = [y for r in subset for y in r["arms"]["native8"]["chosen"]]
        methods = {}
        for name in subset[0]["arms"]:
            blocks = [r["arms"][name] for r in subset]
            def get(field):
                return [v for b in blocks for v in b[field]]
            current = get("chosen")
            counts = dict(n=len(current), teacher_matches=sum(a == b for a, b in zip(current, teacher_ids)),
                          kl=mean(get("kl")), nll=mean(get("nll")))
            if "reachable" in blocks[0]:
                counts.update(reachable=sum(get("reachable")), inside=sum(get("teacher_inside")),
                              mean_support=mean(get("support")), mean_mass=mean(get("mass")))
            if "kl_gap" in blocks[0]:
                gaps = get("kl_gap")
                counts.update(maximum_bracket_gap=max(gaps), average_bracket_gap=mean(gaps),
                              negative_gain_fraction=mean(a < 0 for a in get("gain")))
            methods[name] = counts
        def paired(a, b):
            differences = [mean(r["arms"][a]["kl"]) - mean(r["arms"][b]["kl"]) for r in subset]
            return dict(difference=mean(differences), interval=interval(differences))
        same = [("soft", "positive"), ("soft", "uniform_soft"), ("soft", "reversed_soft"),
                ("joint_soft", "lex_signed"), ("joint_soft", "native5"), ("joint_true_history", "joint_soft")]
        delta8 = max(abs(previous[corpus, r["i"]] - mean(r["arms"]["lex_current8"]["kl"])) for r in subset)
        summary[corpus] = dict(methods=methods, paired_kl={a+"_minus_"+b: paired(a,b) for a,b in same},
                               max_doc_current8_difference_from_native_topk_ties=delta8,
                               max_attention_relative_error=max(r["coda_route_relative_error"] for r in subset))
    vocab, hidden = rows[0]["shape"]
    return dict(model_revision=rows[0]["revision"], wiki_revision=rows[0]["wiki_revision"], seconds=rows[-1]["seconds"],
                inputs_sha256={str(p): digest(p) for p in (raw, reference, old)}, corpora=summary,
                costs=dict(bf16_head_bytes=2*vocab*hidden, bf16_source_vector_bytes=2*hidden,
                           source_vector_stream_by_length={n: 2*hidden*n for n in (128, 512, 32768)},
                           soft_source_macs=vocab*hidden))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for f in ("raw", "reference", "old"):
        parser.add_argument(f, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.raw, args.reference, args.old), indent=2, allow_nan=False))
