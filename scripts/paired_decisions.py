"""Join E114/E116 choices on identical prefixes and price a fifth-loop decision."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from candidate_margins_report import read
from fifth_loop_report import summarize as check_interventions


class Position(NamedTuple):
    shallow: int
    fifth: int
    teacher: int
    attention: int
    ffn: int
    oldkv_ffn: int
    label: int
    rank: int
    gap: float


def paired_positions(reference, interventions):
    decisions = {(r["corpus"], r["i"], r["arm"]): r["chosen"]
                 for r in interventions if r["kind"] == "arm"}
    geometry = {(r["corpus"], r["i"]): r for r in reference
                if r["kind"] == "geometry" and r["source"] == "q4"}
    pairs = {(r["corpus"], r["i"]): r for r in reference if r["kind"] == "pair"}
    positions = {}
    for doc in (r for r in reference if r["kind"] == "document"):
        key = (doc["corpus"], doc["i"])
        arms = ("q4", "current_current", "bf8", "current_replay", "replay_current", "oldkv_current")
        arrays = [decisions[*key, arm] for arm in arms]
        g, pair = geometry[key], pairs[key]
        block = [Position(*v) for v in zip(*arrays, doc["labels"], g["rank"], g["margin"], strict=True)]
        for p, first, second in zip(block, pair["a"], pair["b"], strict=True):
            if (p.shallow != first or (p.rank == 1) != (first == p.teacher)
                    or (p.rank == 2) != (second == p.teacher)):
                raise ValueError(f"shallow ranking disagrees with candidate IDs in {key}")
        positions.setdefault(key[0], []).extend(block)
    return positions


def joint_hits(rows):
    names = {(True, True): "both", (True, False): "attention_only",
             (False, True): "ffn_only", (False, False): "neither"}
    groups = {v: [] for v in names.values()}
    for p in rows:
        groups[names[p.attention == p.teacher, p.ffn == p.teacher]].append(p)
    return {name: {"n": len(group), "oldkv_ffn_hits": sum(p.oldkv_ffn == p.teacher for p in group)}
            for name, group in groups.items()}


def describe(rows):
    repairs = [p for p in rows if p.shallow != p.teacher and p.fifth == p.teacher]
    harms = [p for p in rows if p.shallow == p.teacher and p.fifth != p.teacher]
    return {
        "n": len(rows),
        "teacher_repairs": len(repairs),
        "teacher_losses": len(harms),
        "repair_joint_hits": joint_hits(repairs),
        "loss_joint_hits": joint_hits(harms),
        "repair_rank_2": sum(p.rank == 2 for p in repairs),
        "repair_rank_3_to_8": sum(3 <= p.rank <= 8 for p in repairs),
        "repair_rank_above_8": sum(p.rank > 8 for p in repairs),
        "repair_new_matches_text": sum(p.fifth == p.label for p in repairs),
        "repair_old_matches_text": sum(p.shallow == p.label for p in repairs),
        "matches_text": {arm: sum(getattr(p, arm) == p.label for p in rows)
                         for arm in ("shallow", "fifth", "teacher")},
        "teacher_within_shallow_pair": sum(p.rank <= 2 for p in rows),
        "teacher_within_shallow_eight": sum(p.rank <= 8 for p in rows),
    }


def matrix_budget(root, corpora):
    # Shapes from Huginn bb6621b. E010 counted the physical quantized matrices.
    width, intermediate, vocab = 5280, 17920, 65536
    block = 4 * width**2 + 3 * width * intermediate
    prelude = 2 * 2 * block
    coda_and_head = 2 * 2 * block + 2 * width * vocab
    with (root / "010/weight.jsonl").open() as f:
        quant = json.loads(f.readline())
    full = json.loads((root / "002/bounds.json").read_text())["core_matrix_bytes"]
    injection = full - 2 * quant["weights"]
    core = injection + quant["weights"] // 2 + 2 * quant["nscales_per_bank"]
    frontier = json.loads((root / "013/frontier.json").read_text())
    if (quant["weights"] != 4 * block or quant["group"] != 128
            or injection != 4 * width**2
            or core != round(frontier["wiki16"]["arms"]["q4_10"]["weight_MB"] * 1e6 / 10)):
        raise ValueError("weight geometry differs from the checked-in frontier")
    baseline = prelude + 5 * core + coda_and_head
    free_last_ffn = 2 * 3 * width * intermediate
    by_corpus = {}
    for name, group in corpora.items():
        rate = group["near"]["n"] / group["all"]["n"]
        oracle_gate_bytes = prelude + (4 + rate) * core + coda_and_head
        by_corpus[name] = {
            "escalated_fraction": rate,
            "byte_ratio_full_shallow_readout": baseline / (oracle_gate_bytes + rate * coda_and_head),
            "byte_ratio_free_gate_before_readout": baseline / oracle_gate_bytes,
        }
    return {
        "prelude_bytes": prelude, "packed_core_with_adapter_bytes": core,
        "coda_and_head_bytes": coda_and_head, "five_loop_total_bytes": baseline,
        "break_even_escalated_fraction": core / (core + coda_and_head),
        "last_coda_ffn_bytes": free_last_ffn,
        "byte_ratio_if_last_coda_ffn_free": baseline / (baseline - free_last_ffn),
        "corpora": by_corpus,
    }


def report(root):
    ref_path, arm_path = root / "114/margins.jsonl", root / "116/fifth.jsonl"
    previous = check_interventions(arm_path, ref_path)  # verifies document identities and native predictions
    ref, arms = read(ref_path), read(arm_path)
    corpora = {}
    gap = previous["setup"]["threshold"]
    for name, positions in paired_positions(ref, arms).items():
        near = [p for p in positions if p.gap <= gap]
        stats = {"all": describe(positions), "near": describe(near)}
        expected = previous["corpora"][name]
        full = expected["scores"]["current_current"]
        for cohort, prefix in (("all", ""), ("near", "near_")):
            current = stats[cohort]
            if (current["n"] != expected["n" if cohort == "all" else "near"]
                    or current["teacher_repairs"] != full[prefix + "corrected"]
                    or current["teacher_losses"] != full[prefix + "broken"]):
                raise ValueError(f"cohort differs from E116 in {name} {cohort}")
        corpora[name] = stats
    sources = ("114/margins.jsonl", "116/fifth.jsonl", "010/weight.jsonl", "002/bounds.json", "013/frontier.json")
    return {
        "inputs_sha256": {k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in sources},
        "model_and_data": {k: ref[0][k] for k in ("revision", "bits", "group", "wiki_revision",
                                                  "wiki_test_sha256", "pg19_panel_sha256")},
        "shallow_gap_threshold": gap, "corpora": corpora,
        "matrix_budget": matrix_budget(root, corpora),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, allow_nan=False))
