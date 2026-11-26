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
    result = dict(core_matrix_bytes=2*core, ffn_fraction=ffn/core, kv_bytes_per_layer_position=2*55*96*2,
                  fraction_ffn_reads_candidate=9/16, lengths={})
    for length in sorted({r["length"] for r in rows if r["kind"] == "timing"}):
        means = {arm: statistics.mean(t for r in rows if r.get("length")==length and r.get("arm")==arm
                                       for t in r["decode_ms"]) for arm in ("full16", "native8")}
        fraction = 2*(1 - means["native8"]/means["full16"])
        result["lengths"][length] = dict(full_ms=means["full16"], native8_ms=means["native8"],
            effective_recurrent_fraction=fraction, native8_speed=means["full16"]/means["native8"],
            partial_ffn_speed_if_time_scales_with_weight_bytes=1/(1-fraction*ffn/core*(1-9/16)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    print(json.dumps(estimate(p.parse_args().trace), indent=2))
