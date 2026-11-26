"""Separate the price of sparse word selection from the price of estimating those scores."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from logit_direction import digest, read
from observed_successors_report import interval


def run(args):
    raw, cap, ref = (read(p) for p in (args.positions, args.capture, args.reference))
    if (raw[-1].get("positions") != 896 or raw[0]["capture_sha256"] != digest(args.capture)
            or raw[0]["reference_sha256"] != digest(args.reference) or cap[-1]["positions"] != 896):
        raise ValueError("inputs differ")
    rows = raw[1:-1]
    indexed = {(r["corpus"],r["i"],r["t"]) for r in rows}
    chosen = {(r["corpus"],r["i"],t) for r in cap[1:-1] for t in r["positions"]}
    if indexed != chosen or len(indexed) != len(rows):
        raise ValueError("missing or repeated positions")
    natives = {(r["corpus"],r["i"],r["arm"]): r for r in ref if r["kind"] == "arm" and r["arm"].startswith("native")}
    for r in rows:
        for name, values in r["native"].items():
            if any(v != natives[r["corpus"],r["i"],name][field][r["t"]] for field,v in values.items()):
                raise ValueError("different model outputs")
        for k, arm in r["sizes"].items():
            if (len(set(arm["ids"])) != int(k) or arm["methods"]["best"]["kl"] - arm["lower"] > raw[0]["tolerance"] + 1e-9):
                raise ValueError("incorrect capacity or global certificate")
    summary = {}
    for corpus in ("wiki_test","pg19"):
        subset = [r for r in rows if r["corpus"] == corpus]
        ids = sorted({r["i"] for r in subset})
        def summarize(scores):
            return dict(kl=mean(s["kl"] for s in scores), nll=mean(s["nll"] for s in scores),
                        teacher_matches=sum(s["chosen"] == r["native"]["native8"]["chosen"] for s,r in zip(scores,subset)))
        profile = {str(d): summarize([r["native"][f"native{d}"] for r in subset]) for d in (4,5,6,8)}
        sizes = {}
        for k in ("8","32"):
            values = [r["sizes"][k] for r in subset]
            result = {}
            for n in values[0]["methods"]:
                items = [v["methods"][n] for v in values]
                r = summarize(items)
                r["overlap_with_feasible_best"] = mean(v["overlap"] / int(k) for v in items)
                if "extrapolated" in items[0]:
                    pred = summarize([v["extrapolated"] for v in items])
                    r["extrapolated"] = pred
                    r["score_estimation_excess"] = pred["kl"] - r["kl"]
                result[n] = r
            for n, field in result.items():
                field["support_excess_over_feasible_best"] = field["kl"] - result["best"]["kl"]
            def per_doc(f):
                scores = [mean(f(r) for r in subset if r["i"] == i) for i in ids]
                return dict(mean=mean(scores), interval=interval(scores))
            pairs = {}
            for a in ("current", "drift", "best"):
                for d in (5,6):
                    pairs[f"{a}_minus_native{d}"] = per_doc(lambda r:r["sizes"][k]["methods"][a]["kl"]-r["native"][f"native{d}"]["kl"])
            pairs["drift_minus_current"] = per_doc(lambda r:r["sizes"][k]["methods"]["drift"]["kl"]-r["sizes"][k]["methods"]["current"]["kl"])
            ranks = [rank for v in values for rank in v["ranks"]]
            gaps = [v["methods"]["best"]["kl"] - v["lower"] for v in values]
            sizes[k] = dict(methods=result, mean_lower=mean(v["lower"] for v in values), max_gap=max(gaps),
                            mean_gap=mean(gaps), max_visits=max(v["evaluations"] for v in values),
                            median_visits=median(v["evaluations"] for v in values),
                            optimum_word_ranks=dict(median=median(ranks), above_k=sum(r>int(k) for r in ranks),
                                                    above_128=sum(r>128 for r in ranks), total=len(ranks)),
                            paired_kl=pairs)
        summary[corpus] = dict(positions=len(subset), documents=len(ids), native=profile, sizes=sizes)
    return dict(model_revision=cap[0]["revision"], wiki_revision=cap[0]["wiki_revision"],
                capture_seconds=cap[-1]["seconds"], solve_seconds=raw[-1]["seconds"], disk_bytes=cap[-1]["disk_bytes"],
                inputs_sha256={str(p):digest(p) for p in (args.positions,args.capture,args.reference)}, corpora=summary)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for f in ("positions","capture","reference"):
        parser.add_argument(f,type=Path)
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))
