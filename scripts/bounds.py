"""Byte ceilings for BF16 Huginn and a conditional latency estimate from paired controls."""

import argparse
import json
import statistics
from pathlib import Path


def estimate(trace):
    d, hidden, layers = 5280, 17920, 4
    ffn = layers * 3 * d * hidden
    core = ffn + layers * 4 * d**2 + 2 * d**2  # attention matrices and input injection
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("incomplete timing input")
    kv_per_layer = 2 * 55 * 96 * 2
    result = dict(core_matrix_bytes=2*core, ffn_fraction=ffn/core, kv_bytes_per_layer_position=kv_per_layer,
                  recurrent_layers=layers, fixed_cache_layers=4,
                  weight_kv_crossover_batch_times_tokens=2*core/(layers*kv_per_layer),
                  fraction_ffn_reads_candidate=9/16, lengths={})
    for length in sorted({r["length"] for r in rows if r["kind"] == "timing"}):
        means = {arm: statistics.mean(t for r in rows if r.get("length")==length and r.get("arm")==arm
                                       for t in r["decode_ms"]) for arm in ("full16", "native8")}
        fraction = 2*(1 - means["native8"]/means["full16"])
        no_overhead = {n: 1/(1-fraction+fraction*n/16) for n in (12, 10, 8, 6, 4)}
        fixed_ms = means["full16"]*(1-fraction)
        per_round_ms = means["full16"]*fraction/16
        four_ms = fixed_ms + 4*per_round_ms
        kv_read = length*layers*kv_per_layer
        result["lengths"][length] = dict(full_ms=means["full16"], native8_ms=means["native8"],
            effective_recurrent_fraction=fraction, native8_speed=means["full16"]/means["native8"],
            estimated_fixed_ms=fixed_ms, estimated_ms_per_round=per_round_ms,
            core_kv_read_bytes_per_pass_at_batch_one=kv_read,
            core_traffic_ratio_if_all_kv_reads_disappear=(2*core+kv_read)/(2*core),
            predicted_speed_zero_cost_fill=no_overhead,
            fill_budget_ms_to_keep_speed_1_5=means["full16"]/1.5-means["native8"],
            predicted_speed_8_to_4=means["native8"]/four_ms,
            predicted_speed_5_to_4=(fixed_ms+5*per_round_ms)/four_ms,
            predicted_speed_6_to_4=(fixed_ms+6*per_round_ms)/four_ms,
            fill_budget_ms_8_to_4_at_speed_1_5=means["native8"]/1.5-four_ms,
            partial_ffn_speed_if_time_scales_with_weight_bytes=1/(1-fraction*ffn/core*(1-9/16)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    print(json.dumps(estimate(p.parse_args().trace), indent=2))
