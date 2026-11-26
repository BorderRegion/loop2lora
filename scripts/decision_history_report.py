"""Summarize complete paired decisions, numerical alternatives and factorial interventions."""

import argparse
from itertools import permutations, product
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read


TEACHERS = ("full4", "fp32", "sdpa")
CANDIDATES = ("14wide", "14last", "14dense", "134dense")
FACTORS = tuple("".join(str(x) for x in v) for v in product((0, 1), repeat=3))


def marginal(gaps):
    values = [0., 0., 0.]
    for order in permutations(range(3)):
        state = ["0", "0", "0"]
        old = gaps["000"]
        for axis in order:
            state[axis] = "1"
            new = gaps["".join(state)]
            values[axis] += (old - new) / 6
            old = new
    if abs(sum(values) - gaps["000"] + gaps["111"]) > 1e-7:
        raise ValueError("incomplete attribution")
    return dict(zip(("earlier_history", "terminal_boundary", "terminal_read"), values))


def summarize(raw, questions_path):
    rows = read(raw)
    spec = json.loads(questions_path.read_text())
    books = {}
    pairs = {}
    all_robust = 0
    all_retained = 0
    for done in (r for r in rows if r["kind"] == "document_complete"):
        i = done["i"]
        book = spec["books"][i]
        records = [r for r in rows if r["kind"] == "query" and r["i"] == i]
        qids = [q["id"] for q in book["questions"]]
        by_id = {(r["query"], r["swap"]): r for r in records}
        js = {r["query"]: r["fp32_js"] for r in rows if r["kind"] == "pair" and r["i"] == i}
        if len(records) != 2 * len(qids) or set(js) != set(qids):
            raise ValueError("missing original or swapped decisions")
        def get(q, s, a):
            return by_id[q, s]["arms"][a]
        def both(q, a):
            return all(get(q, s, a)["margin"] > 0 for s in (0, 1))
        robust = [q for q in qids if both(q, "full4") and both(q, "fp32")]
        all_robust += len(robust)
        arms = {}
        for a in TEACHERS + CANDIDATES + FACTORS:
            retained = [q for q in robust if both(q, a)]
            arms[a] = dict(pairs=sum(both(q, a) for q in qids), retained=len(retained),
                           lost=[q for q in robust if q not in retained],
                           mean_kl=mean(r["arms"][a]["kl"] for r in records),
                           mean_kl_from_fp32=mean(r["arms"][a]["kl_from_fp32"] for r in records),
                           mean_gold_nll=mean(r["arms"][a]["gold_nll"] for r in records),
                           correct_top=sum(r["arms"][a]["top"] == r["gold"] for r in records))
            if a in records[0]["seconds"]:
                arms[a]["median_ms"] = 1000 * median(r["seconds"][a] for r in records)
        all_retained += arms["14last"]["retained"]
        for a in TEACHERS + CANDIDATES:
            arms[a]["speed_vs_full"] = arms["full4"]["median_ms"] / arms[a]["median_ms"]
        for q in qids:
            pairs[q] = dict(robust=q in robust, all_three=q in robust and both(q, "sdpa"),
                            teacher_margins={a: [get(q,s,a)["margin"] for s in (0,1)] for a in TEACHERS},
                            fp32_js=js[q], margins={a: [get(q,s,a)["margin"] for s in (0,1)]
                                                   for a in FACTORS + CANDIDATES})
        shapley = marginal({a: arms[a]["mean_kl"] for a in FACTORS})
        materials = [r for r in rows if r["kind"] == "material" and r["i"] == i]
        target = arms["14last"]
        alternatives = [a for a in ("14dense", "134dense")
                        if arms[a]["median_ms"] <= target["median_ms"] and arms[a]["retained"] >= target["retained"]
                        and arms[a]["mean_kl"] <= target["mean_kl"]]
        books[book["name"]] = dict(questions=len(qids), robust=robust,
            three_teacher=[q for q in robust if both(q,"sdpa")],
            teacher_membership={a:[q for q in qids if both(q,a)] for a in TEACHERS},
            js_mean=mean(js.values()), js_min=min(js.values()), js_max=max(js.values()),
            kl_reduction_vs_wide=1-target["mean_kl"]/arms["14wide"]["mean_kl"],
            ordinary_dominates_last=alternatives, kl_contributions=shapley, arms=arms,
            max_earlier=max(r["checks"]["earlier_max"] for r in records),
            max_endpoint_logp=max(max(r["checks"]["independent_max_logp"].values()) for r in records),
            build_s=[r["build_s"] for r in materials], index_s=[r["index_s"] for r in materials],
            seconds=done["seconds"])
    gates = dict(complete=len(books)==len(spec["books"]) and not rows[-1]["reason"],
                 coverage=all_robust>=10 and all(len(b["robust"])>=4 for b in books.values()),
                 retention=all_robust>0 and all_retained/all_robust>=.9,
                 distribution=all(b["kl_reduction_vs_wide"]>=.25 for b in books.values()),
                 speed=all(b["arms"]["14last"]["speed_vs_full"]>=1.15 for b in books.values()),
                 ordinary_competition=all(not b["ordinary_dominates_last"] for b in books.values()))
    return dict(books=books, pairs=pairs, robust_pairs=all_robust, retained_14last=all_retained,
                gates=gates, advance_14last=all(gates.values()), complete=rows[-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("questions", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.raw,args.questions), indent=2, allow_nan=False))
