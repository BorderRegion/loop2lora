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


def resident_cohorts(models, manifest_path, token_path, cap):
    manifest = json.loads(manifest_path.read_bytes())
    if digest(token_path) != manifest["token_cache_sha256"]:
        raise ValueError("capacity inputs differ from the service manifest")
    tokens = json.loads(token_path.read_bytes())
    panels = []
    for family, configs in models.items():
        for config in configs:
            depth = config["depth"]
            weight = config["bf16_known_resident_weight_bytes"]
            per_token = config["full_kv_bytes_per_position"]
            eligible = [r for r in manifest["requests"]
                        if r["split"] == "development" and r[family + "_depth"] == depth]
            eligible.sort(key=lambda r: (abs(r["models"][family]["tokens"] - 128), r["row"]))
            for width in (1, 2, 4, 8, 16, 32):
                chosen = eligible[:width]
                if len(chosen) != width:
                    raise ValueError("not enough eligible requests for the registered cohort")
                sequences = sorted(tokens[str(r["row"])][family] for r in chosen)
                positions = sum(map(len, sequences))
                if positions != sum(r["models"][family]["tokens"] for r in chosen):
                    raise ValueError("manifest length disagrees with the native input")
                # In lexicographic order, each sequence adds precisely its suffix
                # after its longest common prefix with the previous sequence.
                shared = sum(next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                                  min(len(a), len(b))) for a, b in zip(sequences, sequences[1:]))
                floor = weight + per_token * (positions - shared)
                panels.append(dict(model=family, depth=depth, concurrency=width,
                                   rows=[r["row"] for r in chosen], prefix_positions=positions,
                                   granted_shared_positions=shared, unshared_bytes=weight+per_token*positions,
                                   prefix_shared_floor_bytes=floor, exceeds_cap_after_sharing=floor>cap))
    return dict(manifest_sha256=digest(manifest_path), token_ids_sha256=manifest["token_cache_sha256"],
                scope="simultaneous dense BF16 resident prompt KV, native weights; all equal token prefixes "
                      "may share even with different seeds; no output KV, workspaces or graph pools charged",
                panels=panels)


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
    if args.manifest:
        result["cohorts"] = resident_cohorts(result["models"], args.manifest, args.token_ids,
                                              result["memory_cap_bytes"])
    with args.output.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("azure",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--token-ids", type=Path)
    args = p.parse_args()
    if bool(args.manifest) != bool(args.token_ids):
        p.error("cohort capacity requires both --manifest and --token-ids")
    main(args)
