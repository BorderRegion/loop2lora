"""Check new documents, causal refresh ages, and quality-matched native depth."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

from candidate_margins_report import read


def report(raw, books, previous, budget):
    rows = read(raw)
    setup = rows[0]
    if rows[-1]["kind"] != "complete" or rows[-1]["documents"] != 16:
        raise ValueError("incomplete independent panel")
    if (setup["books_sha256"] != hashlib.sha256(books.read_bytes()).hexdigest()
            or setup["previous_sha256"] != hashlib.sha256(previous.read_bytes()).hexdigest()):
        raise ValueError("source identity mismatch")
    panel = json.loads(books.read_text())
    old = read(previous)
    titles = {r["meta"]["article"] for r in old if r["kind"] == "document" and r["corpus"] == "wiki_test"}
    docs = {(r["corpus"], r["i"]):r for r in rows if r["kind"] == "document"}
    arms = {(r["corpus"], r["i"], r["arm"]):r for r in rows if r["kind"] == "arm"}
    modes, depths, anchors = setup["modes"], setup["depths"], setup["anchors"]
    names = ["bf16_depth16"] + [f"q{t}" for t in depths] + modes
    if len(arms) != len(names)*16 or len(docs) != 16:
        raise ValueError("duplicate or missing native/candidate outputs")
    if set(docs["wiki_test", i]["meta"]["article"] for i in range(8)) & titles:
        raise ValueError("old WikiText article")
    if [docs["pg19", i]["meta"]["name"] for i in range(8)] != [b["name"] for b in panel["books"]]:
        raise ValueError("PG-19 order differs")
    visits = [(t, l) for t in range(1,17) if t not in anchors for l in range(4)]
    result = {}
    for corpus in ("wiki_test", "pg19"):
        scores = {}
        for name in names:
            panel_rows = [arms[corpus, i, name] for i in range(8)]
            selected = total = 0.
            after_anchor = {t: [0., 0.] for t in (1, 2, 3)}
            ages = [0, 0, 0]
            for i, r in enumerate(panel_rows):
                if len(docs[corpus,i]["labels"]) != 128 or len(r["chosen"]) != 128:
                    raise ValueError("window size differs")
                for metric in ("kl_bf", "kl_q", "nll"):
                    vals = r["token_"+metric]
                    if len(vals) != 128 or not isclose(r[metric], mean(vals), abs_tol=2e-6):
                        raise ValueError("document and token metrics disagree")
                if name in modes:
                    for (t, _), (part, whole, *counts) in zip(visits, r["visits"], strict=True):
                        oldest = t-max(a for a in anchors if a < t)
                        width = setup.get("widths", {}).get(name, 4480)
                        if (sum(counts) != 128*width or any(counts[oldest:]) or part < 0
                                or part > whole*(1+1e-5) or len(counts) != 3):
                            raise ValueError("invalid row age or retained energy")
                        for j in range(3):
                            ages[j] += int(counts[j])
                        selected += part
                        total += whole
                        after_anchor[oldest][0] += part
                        after_anchor[oldest][1] += whole
            values = {k:mean(r[k] for r in panel_rows) for k in ("kl_bf", "kl_q", "nll", "top1_bf")}
            if name in modes:
                values["own_weighted_energy"] = selected/total
                values["selected_age_fractions"] = [v/sum(ages) for v in ages]
                values["energy_by_distance_from_full_anchor"] = {t: got / all_energy for t,(got,all_energy)
                                                                 in after_anchor.items()}
                values["docs_KL_bf_at_most_q14"] = sum(r["kl_bf"] <= arms[corpus,i,"q14"]["kl_bf"]
                                                        for i,r in enumerate(panel_rows))
                if name == "sketch_delta":
                    pairs = [r["projection_energy"] for r in panel_rows]
                    values["observed_displacement_energy"] = sum(x[0] for x in pairs) / sum(x[1] for x in pairs)
            scores[name] = values
        if abs(scores["bf16_depth16"]["kl_bf"]) > 1e-7 or abs(scores["q16"]["kl_q"]) > 1e-7:
            raise ValueError("native self KL is nonzero")
        for name in modes:
            s = scores[name]
            s["matched_native_depths"] = [t for t in depths if s["kl_bf"] <= scores[f"q{t}"]["kl_bf"]
                                         and s["kl_q"] <= scores[f"q{t}"]["kl_q"]
                                         and s["nll"] <= scores[f"q{t}"]["nll"]+.03]
        result[corpus] = scores
    ledger = json.loads(budget.read_text())["matrix_budget"]
    fixed = ledger["prelude_bytes"] + ledger["coda_and_head_bytes"]
    core = ledger["packed_core_with_adapter_bytes"]
    d, m = 5280, 17920
    ffn = 4*(3*m*d//2 + 2*(2*m*((d+127)//128) + d*((m+127)//128)))
    candidate = fixed+16*core-10*.75*ffn
    passing = {t:[n for n in modes if all(t in result[c][n]["matched_native_depths"] for c in result)]
               for t in depths}
    result = dict(setup=setup, complete=rows[-1], corpora=result, passing=passing,
                  candidate_matrix_bytes=int(candidate),
                  extra_bytes_per_partial_round_for_speed_over_q14={
                      str(target):((fixed+14*core)/target - candidate)/10 for target in (1.10, 1.15, 1.17)},
                  native_to_candidate_matrix_byte_ratios={t:(fixed+t*core)/candidate for t in depths})
    if "rank" in setup:
        bank = 2*4*(d+2*m)*setup["rank"]
        wider = 4*(setup["widths"]["wide_distance"]-4480)*(3*d//2+4*((d+127)//128))
        charges = dict(sketch_delta=14*bank, sketch_absolute=10*bank, wide_distance=10*wider,
                       distance=0, true_delta=0)
        result["routing_matrix_budget"] = {
            name: dict(extra_bytes=charge, ratio_to_q14=(fixed+14*core)/(candidate+charge))
            for name, charge in charges.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "books", "previous", "budget"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    print(json.dumps(report(args.raw, args.books, args.previous, args.budget), indent=2, allow_nan=False))
