"""Check the causal anchor panel and summarize prediction and reconstruction separately."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def index(rows, kind, *keys):
    selected = [row for row in rows if row["kind"] == kind]
    result = {tuple(row[k] for k in keys): row for row in selected}
    if len(result) != len(selected):
        raise ValueError(f"duplicate {kind} row")
    return result


def quality_gate(row, copy):
    return row["kl"] <= min(.02, .8 * copy["kl"]) and row["nll_excess"] <= .05


def summarize(raw, ordinary, packed):
    setup = raw[0]
    if raw[-1]["kind"] != "complete" or any(
        src[0][key] != setup[key] for src in (ordinary, packed)
        for key in ("revision", "prefix", "seed")
    ):
        raise ValueError("incomplete experiment or incompatible controls")
    n, early, late, rank = (setup[k] for k in ("prefix", "early", "late", "rank"))
    if (n, early, late, rank, setup["train"]) != (32704, 1024, 3072, 64, 512):
        raise ValueError("changed panel geometry")
    base, quant = [index(src, "arm", "i", "arm") for src in (ordinary, packed)]
    panels = [index(src, "document", "i") for src in (ordinary, packed)]
    arms = index(raw, "arm", "i", "arm")
    installs = index(raw, "installation", "i", "arm")
    basis = index(raw, "basis", "i")
    paid = index(raw, "paid_trace", "i")
    ends = index(raw, "document_complete", "i")
    books = {}
    for (i,), doc in index(raw, "document", "i").items():
        if any(doc[k] != panel[i,][k] for panel in panels for k in
               ("name", "token_sha256", "labels", "char_offset")):
            raise ValueError("different held-out continuation")
        expected_blocks = list(range(early//64)) + list(range((n-late)//64, n//64))
        if doc["blocks"] != expected_blocks or paid[i,]["active"] != early+late:
            raise ValueError("wrong causal refresh support")
        cohort = {arm: row for (j, arm), row in arms.items() if j == i}
        native = cohort["native"]
        for arm in ("native", "three"):
            row, old = cohort[arm], base[i, arm]
            if (row["top"] != old["top"] or abs(row["kl"]-old["kl"]) > .001 or
                max(abs(a-b) for a,b in zip(row["nll"], old["nll"], strict=True)) > .02):
                raise ValueError("ordinary control drift")
        required = {"native", "three", "copy", "true_missing", "global_oracle", "layer_oracle",
                    "global_single", "global_pair"}
        if quality_gate(cohort["layer_oracle"], cohort["copy"]):
            required.update(("layer_single", "layer_pair"))
        if set(cohort) != required:
            raise ValueError("wrong set of conditional comparisons")
        result = {}
        for arm, row in cohort.items():
            if any(len(row[k]) != 64 for k in ("token_kl", "nll", "top")):
                raise ValueError("missing scored position")
            excess = mean(x-y for x,y in zip(row["nll"][1:], native["nll"][1:], strict=True))
            if not isclose(row["kl"], mean(row["token_kl"][1:]), abs_tol=1e-8) or not isclose(
                row["nll_excess"], excess, abs_tol=1e-7
            ):
                raise ValueError("reported mean disagrees with raw scores")
            out = {k:row[k] for k in ("kl", "nll_excess")}
            out["kl_reduction_vs_copy"] = 1 - row["kl"]/cohort["copy"]["kl"]
            if (i, arm) in installs:
                install = installs[i, arm]
                stats = install["layer_kv_error_and_energy"]
                if len(stats) != 24:
                    raise ValueError("missing physical layer")
                out["residual_error_ratio_kv"] = [
                    sum(layer[k][0] for layer in stats)/sum(layer[k][1] for layer in stats)
                    for k in range(2)
                ]
                out["diagnostic_install_s"] = install["seconds"]
            result[arm] = out
        if result["copy"]["residual_error_ratio_kv"] != [1.,1.] or result["true_missing"]["residual_error_ratio_kv"] != [0.,0.]:
            raise ValueError("withheld row controls disagree")
        deployable = {key: quality_gate(cohort[key], cohort["copy"]) for key in required
                      if key.endswith(("_pair", "_single"))}
        if any(deployable.values()) != ends[i,]["paid_pass"]:
            raise ValueError("inconsistent stopping rule")
        books[doc["name"]] = dict(arms=result, paid_pass=deployable, paid_trace=paid[i,],
                                  basis=basis[i,], document_s=ends[i,]["seconds"],
                                  full_coverage_int4_kl=quant[i,"packed"]["kl"])
    if len(books) == 1 and raw[-1]["reason"] not in ("no paid predictor passes", "first book time limit"):
        raise ValueError("missing second book without decision")
    omitted = n-early-late
    return dict(revision=setup["revision"], input_books=books, stop=raw[-1], omitted=omitted,
                fp16_coordinates_bytes=dict(joint=omitted*rank*2, by_layer=omitted*rank*2*24),
                fp16_dictionary_bytes=24*rank*2*16*128*2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "ordinary", "packed"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = summarize(*(records(getattr(args,key)) for key in ("raw", "ordinary", "packed")))
    print(json.dumps(result, indent=2, sort_keys=True))
