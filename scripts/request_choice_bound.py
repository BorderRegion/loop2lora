"""Bound document-level selection using measured paths with their own complete histories."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean

import numpy as np
import scipy

from logit_direction import digest, read
from native_mixture_bound import solve


FIELDS = ("teacher_kl", "text_nll", "teacher_disagreement")
LIMIT = (0.0, 0.05, 0.01)
NATIVE = [f"native{depth}" for depth in (4, 5, 6, 8)]
TARGETS = ("native5", "native6")
RUNS = ("128/blocks", "129/refresh", "130/history")
INPUTS = (
    "002/bounds.json", "022/shortlist.jsonl", "024/lora.pt", "025/text.jsonl",
    "114/margins.jsonl", "117/summary.json", "128/blocks.jsonl", "128/summary.json",
    "129/refresh.jsonl", "129/summary.json", "130/history.jsonl", "130/summary.json",
)


def read_table(path):
    rows = read(path)
    if rows[-1]["kind"] != "complete":
        raise ValueError(f"incomplete {path}")
    return rows


def index(rows, kind, *extra):
    fields = ("corpus", "i", *extra)
    selected = {}
    for row in rows:
        if row["kind"] == kind:
            key = tuple(row[field] for field in fields)
            if key in selected:
                raise ValueError(f"duplicate {kind} record for {key}")
            selected[key] = row
    return selected


def quality(row, teacher):
    if not len(row["kl"]) == len(row["nll"]) == len(teacher):
        raise ValueError("incomplete prompt window")
    different = sum(a != b for a, b in zip(row["chosen"], teacher, strict=True))
    return [mean(row["kl"]), mean(row["nll"]), different / len(teacher)]


def audit_certificate(data, costs, names, target, result):
    """Use exact rational arithmetic on the observed inputs to verify the primal and dual."""
    price = {name: Fraction(costs[name], 10**9) for name in names}
    multipliers = [Fraction(v) for v in result["price_multipliers"]]
    if min(multipliers) < 0:
        raise ValueError("negative dual price")
    objective, lower = Fraction(), Fraction()
    changes = [Fraction() for _ in FIELDS]
    count = len(result["plan"])
    for i, plan in enumerate(result["plan"]):
        if abs(sum(map(Fraction, plan.values())) - 1) > 1e-8 or min(plan.values()) < 0:
            raise ValueError("invalid distribution over methods")
        target_row = list(map(Fraction, data[target][i]))
        delta = {
            name: [Fraction(v) - t for v, t in zip(data[name][i], target_row, strict=True)]
            for name in names
        }
        lower += min(
            price[name] + sum(m * d for m, d in zip(multipliers, delta[name], strict=True))
            for name in names
        )
        for name, probability in plan.items():
            weight = Fraction(probability)
            objective += weight * price[name]
            for j, change in enumerate(delta[name]):
                changes[j] += weight * change
    lower = lower / count - sum(m * Fraction(b) for m, b in zip(multipliers, LIMIT, strict=True))
    primal = objective / count
    excess = max(d / count - Fraction(b) for d, b in zip(changes, LIMIT, strict=True))
    if excess > 1e-8 or abs(primal - lower) > 2e-6 or abs(float(primal) - result["mean_GB"]) > 1e-7:
        raise ValueError("independent request certificate failed")
    return dict(primal_GB=float(primal), dual_exact_GB=str(lower), gap_GB=float(primal - lower))


def method_prices(core, ledger, summaries, arms):
    block, refresh, history = summaries
    blocks, channel_rows, history_rows = arms
    fixed = ledger["prelude_bytes"] + ledger["coda_and_head_bytes"]
    costs = {name: fixed + int(name[6:]) * core for name in NATIVE}
    costs["merged4"] = costs["native4"]
    sources = {}

    def add(name, rows, arm, extra):
        costs[name] = costs["native4"] + extra
        sources[name] = (rows, arm)

    injection, layer = block["injection"], block["one_block"]
    for mask in range(16):
        add(f"blocks_{mask}", blocks, f"mask{mask}", injection + mask.bit_count() * layer)
    for label in ("motion", "cycle"):
        add(f"blocks_{label}", blocks, label, injection + layer)
    for label in ("past0", "past1", "past2", "past3", "past_motion"):
        add(f"blocks_{label}", blocks, label, injection)
    for mode in ("fixed", "spread", "all_heads", "ffn_only", "full"):
        for steps in (1, 2):
            if (mode, steps) == ("full", 1):
                continue  # Same path as blocks_15, already charged.
            add(f"spread_{mode}{steps}", channel_rows, f"{mode}{steps}", steps * refresh["partial_bytes"][mode])
    for mode in ("new_k", "new_v", "new_kv", "write_k", "write_v", "write_kv", "shifted_kv"):
        for steps in (1, 2):
            extra = steps * history["physical_weights_and_kv"][mode]["total"]
            add(f"history_{mode}{steps}", history_rows, f"{mode}{steps}", extra)
    return costs, sources


def solve_menus(data, costs, sources, target):
    menus = {
        "native": NATIVE,
        "native_lora": NATIVE + ["merged4"],
        "native_partial": NATIVE + list(sources),
        "all": list(costs),
    }
    fits = {}
    for menu, names in menus.items():
        fit = solve(data, costs, names, target, keys=FIELDS, limit=LIMIT, record_plan=True)
        fit["certificate"] = audit_certificate(data, costs, names, target, fit)
        fit["shares"] = {name: value for name, value in fit["shares"].items() if value > 1e-10}
        fits[menu] = fit
    prices = {menu: result["mean_GB"] for menu, result in fits.items()}
    for menu in ("native_partial", "native_lora"):
        if prices["all"] > prices[menu] + 1e-7 or prices[menu] > prices["native"] + 1e-7:
            raise ValueError("expanded menu increased optimum")
    return dict(
        fits=fits,
        gain_over_native=prices["native"] / prices["native_partial"],
        gain_over_native_lora=prices["native_lora"] / prices["all"],
    )


def report(root):
    hashes = {name: digest(root / name) for name in INPUTS}
    early = read_table(root / "022/shortlist.jsonl")
    reference = read_table(root / "114/margins.jsonl")
    merged = read_table(root / "025/text.jsonl")
    model = reference[0]
    if (merged[0]["reference"] != early[0] or merged[0]["checkpoint_sha256"] != hashes["024/lora.pt"]
            or model["revision"] != early[0]["model_revision"] or model["wiki_test_sha256"] != early[0]["wiki_sha256"]
            or model["pg19_panel_sha256"] != early[0]["book_panel_sha256"]):
        raise ValueError("merged comparator uses a different model or panel")

    original, early_docs = index(reference, "document"), index(early, "document")
    merged_rows = index(merged, "article", "arm")
    summaries, arms, panels = [], [], []
    for run in RUNS:
        raw = read_table(root / f"{run}.jsonl")
        summary = json.loads((root / Path(run).parent / "summary.json").read_text())
        source_hashes = summary["inputs_sha256"]
        if any(hashes[name.removeprefix("evidence/")] != value for name, value in source_hashes.items()):
            raise ValueError(f"inconsistent price sources for {run}")
        if raw[0]["reference_sha256"] != hashes["114/margins.jsonl"] or raw[0]["revision"] != model["revision"]:
            raise ValueError(f"different model or reference in {run}")
        summaries.append(summary)
        panels.append(index(raw, "document"))
        arms.append(index(raw, "arm", "arm"))
    if any(panel.keys() != original.keys() for panel in [early_docs, *panels]):
        raise ValueError("different document panels")

    core = json.loads((root / "002/bounds.json").read_text())["core_matrix_bytes"]
    ledger = json.loads((root / "117/summary.json").read_text())["matrix_budget"]
    costs, sources = method_prices(core, ledger, summaries, arms)
    result = {}
    for corpus in sorted({key[0] for key in original}):
        keys = sorted(key for key in original if key[0] == corpus)
        rows = {name: [] for name in costs}
        for key in keys:
            document, earlier = original[key], early_docs[key]
            if (document["meta"] != earlier["metadata"] or document["seed"] != earlier["seed"]
                    or len(document["labels"]) != earlier["length"]):
                raise ValueError(f"different document in LoRA reference for {key}")
            if any(panel[key][f] != document[f] for panel in panels for f in ("token_sha256", "labels", "seed")):
                raise ValueError(f"different token inputs for {key}")
            teacher = arms[0][key + ("native8",)]["chosen"]
            for name in NATIVE + ["merged4"]:
                row = merged_rows[key + (name,)]
                metrics = [row["kl"], row["nll"], 1 - row["top1"]]
                if name in NATIVE:
                    native_metrics = quality(arms[0][key + (name,)], teacher)
                    if not np.allclose(metrics, native_metrics, atol=2e-6, rtol=0):
                        raise ValueError(f"native control differs from LoRA comparison for {key} {name}")
                    metrics = native_metrics
                rows[name].append(metrics)
            for name, (source, arm) in sources.items():
                rows[name].append(quality(source[key + (arm,)], teacher))

        values = {name: np.asarray(v, dtype=np.float64) for name, v in rows.items()}
        common = {name: v.mean(axis=0, keepdims=True) for name, v in values.items()}
        levels = {}
        for routing, data in (("common", common), ("per_request", values)):
            for target in TARGETS:
                levels[f"{routing}_{target}"] = solve_menus(data, costs, sources, target)
        ceilings, after_four = {}, {}
        four_pass_cost = costs["native4"] / 1e9
        for target in TARGETS:
            best = levels[f"per_request_{target}"]["fits"]["all"]["mean_GB"]
            common_baseline = levels[f"common_{target}"]["fits"]["native_lora"]["mean_GB"]
            ceilings[target] = dict(fixed_native_to_all=costs[target] / 1e9 / best,
                                    common_native_lora_to_all=common_baseline / best)
            after_four[target] = dict(
                four_pass_floor_GB=four_pass_cost,
                max_ratio_to_common_native_lora=common_baseline / four_pass_cost,
                extra_GB_for_1_15_vs_common_native_lora=common_baseline / 1.15 - four_pass_cost,
                extra_GB_for_1_15_vs_fixed_native=costs[target] / 1e9 / 1.15 - four_pass_cost,
            )
        result[corpus] = dict(documents=[key[1] for key in keys], targets={t: common[t][0].tolist() for t in TARGETS},
                              levels=levels, aggregate_merged4=common["merged4"][0].tolist(),
                              perfect_request_vs_fixed_reference=ceilings, paid_four_pass_floor=after_four)
    return dict(corpora=result, quality_fields=FIELDS, quality_slack=LIMIT, cost_bytes=costs,
                eligible_partial_actions=len(sources), inputs_sha256=hashes, scipy=scipy.__version__,
                numpy=np.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, allow_nan=False))
