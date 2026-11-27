"""Compute optimistic resident-KV capacity and mandatory dense-core demand."""

import argparse
import csv
import json
from pathlib import Path

from elastic_gate_inputs import AZURE_SHA, digest, ticks


def calculate(d, intermediate, vocab, pre, core, post, inject, depth, lengths, seconds):
    projections = [(d, 3*d), (d, d), (d, 2*intermediate), (intermediate, d)]
    block_params = sum(k*n for k,n in projections)
    block_flops = sum((2*k-1)*n for k,n in projections)
    adapter_params = 2*d*d if inject else 0
    adapter_flops = (4*d-1)*d if inject else 0
    # Count exactly one embedding matrix, omitting norms, biases and any untied head.
    weights = 2*(vocab*d + (pre+core+post)*block_params + adapter_params)
    kv_per_position = 4*d*(pre + depth*core + post)
    per_input = depth*(core*block_flops + adapter_flops)
    cap = 42*2**30
    return dict(depth=depth, core_only_flop_floor_per_position=per_input,
                bf16_known_resident_weight_bytes=weights, full_kv_bytes_per_position=kv_per_position,
                max_resident_distinct_requests={str(n):(cap-weights)//(n*kv_per_position)
                                                for n in (128,512,2048)},
                raw_prompt_core_seconds_at_100_tflops=sum(lengths)*per_input/1e14,
                raw_prompt_core_demand_in_device_equivalents=sum(lengths)*per_input/(seconds*1e14))


def main(args):
    assert digest(args.azure) == AZURE_SHA
    with args.azure.open() as f:
        rows = list(csv.DictReader(f))
    seconds=(ticks(rows[-1]["TIMESTAMP"])-ticks(rows[0]["TIMESTAMP"]))/1e7
    lengths=[min(2048, int(r["ContextTokens"])) for r in rows]
    # The 2048 cap gives the same conservative prompt demand screen for both models.
    result=dict(trace_sha256=AZURE_SHA, duration_s=seconds, requests=len(rows),
                prompt_token_count_capped_at_2048=sum(lengths), no_prefix_reuse=True,
                precision="BF16", traffic_scope="full resident dense history incl. nonloop blocks",
                compute_scope="core projections only, inputs capped at 2048, ignores all generated tokens",
                hardware_spec="https://docs.mthreads.com/s4000/s4000-doc-online/product_specifications/",
                peak_bf16_tflops=100, memory_cap_bytes=42*2**30, models={})
    for model, dimensions, depths in [
        ("huginn", (5280,17920,65536,2,4,2,True), (16,32)),
        ("ouro", (2048,5632,49152,0,24,0,False), (4,8)),
    ]:
        result["models"][model]=[calculate(*dimensions, depth,lengths,seconds) for depth in depths]
    with args.output.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("azure",type=Path)
    p.add_argument("output",type=Path)
    main(p.parse_args())
