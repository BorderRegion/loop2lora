"""Price changes relative to an already sparse decoder and invert its target latency and byte budgets."""

import argparse
import json
from math import isclose
from pathlib import Path

from core_depth_report import report as depth_report
from shared_query_response_report import report as response_report


def calculate(root):
    def load(name):
        return json.loads((root / name).read_text())

    prices = load("046/bounds.json")
    depths = depth_report(root / "047/core.jsonl", root / "043/coupled.jsonl")
    responses = response_report(root / "091/resumed.jsonl", root / "089/questions.json", root / "046/bounds.json")
    horizons = load("086/bounds.json")
    questions = load("089/summary.json")
    if len({r["revision"] for r in (prices, depths, responses, horizons, questions)}) != 1 or prices["length"] != 32768:
        raise ValueError("different model revision or decoder geometry")
    attn, ffn = prices["per_loop_attention_matrices"], prices["per_loop_ffn_matrices"]
    fixed = prices["head_bytes"] + 4 * (attn + ffn)
    directory = prices["first_loop_key_directory"]
    per_word = prices["per_loop_kv_all"] / prices["length"]
    near = prices["common_tokens_mean"]
    wide = prices["reference_bytes"]
    if not isclose(wide, fixed + directory + 4 * (near + 4096) * per_word):
        raise ValueError("strong baseline no longer reproduces the original word geometry")
    cases = {}
    def add(name, payload):
        cases[name] = dict(bytes=payload, vs_wide=wide / payload, vs_dense=prices["full_bytes"] / payload)
    for changed in range(1, 5):
        for width in (0, 1024):
            add(f"{changed}_late_to_{width}", wide - changed * (4096 - width) * per_word)
    add("free_directory", wide - directory)
    for n in (1, 2):
        add(f"{n}_free_ffn_reads", wide - n * ffn)
    add("two_full_cores_at_wide", wide - 2 * (attn + ffn + (near + 4096) * per_word))
    goals = {}
    for speed in (1.10, 1.20, 1.25, 1.30):
        limit = wide / speed
        kv_budget = limit - fixed - directory
        goals[f"{speed:.2f}"] = dict(
            allowed_total_bytes=limit, allowed_kv_bytes=kv_budget,
            allowed_remote_per_visit_at_four_full_cores=kv_budget / (4 * per_word) - near,
            fraction_of_two_ffn_reads_to_eliminate_at_unchanged_kv=(wide - limit) / (2 * ffn),
        )
    actual = {}
    for name, book in depths["books"].items():
        four, three, two = [book[a] for a in ("shared4096_previous", "shared3", "shared2")]
        limit = four["median_ms"] / 1.30
        actual[name] = dict(wide_ms=four["median_ms"], full_ms=book["full4"]["median_ms"], limit_ms=limit,
                            after_three_ms=limit - three["median_ms"], after_two_ms=limit - two["median_ms"],
                            kl_two=two["kl"], target_kl=.02, fraction_recovery_at_two=1 - .02 / two["kl"])
    window = {}
    for n in (64, 512):
        values = [book["comparisons"]["free_repair"]["at"][str(n)]["common_decoder_ratio"]
                  for book in horizons["books"].values()]
        window[str(n)] = dict(low=min(values), high=max(values), extrapolated=n > horizons["measured_output_limit"])
    packed = {name: {arm: book["arms"][arm]["median_ms"] for arm in ("full", "wide", "last")}
              for name, book in questions["books"].items()}
    return dict(revision=prices["revision"], length=prices["length"], scope="single token unless marked packed",
                bytes=dict(full=prices["full_bytes"], wide=wide, fixed_four_and_head=fixed, index=directory,
                           kv_per_historical_token_per_loop=per_word, mean_near=near),
                scenarios=cases, targets=goals, measured_depth=actual, prefill_only_window=window,
                known_29_token_query_ms=packed,
                previous_full_to_one_narrow_ideal={
                    n: {task: row["ideal_full_to_candidate_payload"] for task, row in tasks.items()}
                    for n, tasks in responses["books"].items()
                },
                decisions=dict(stop_single_wide_loop=cases["1_late_to_0"]["vs_wide"] < 1.1,
                               need_multi_loop_or_matrix=goals["1.30"]["allowed_remote_per_visit_at_four_full_cores"] < 409.6
                               and min(r["after_two_ms"] for r in actual.values()) > 20))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(calculate(parser.parse_args().evidence), indent=2, allow_nan=False))
