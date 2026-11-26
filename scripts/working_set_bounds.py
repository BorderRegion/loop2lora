"""Compare decode payload opportunities with the measured four-loop wide sparse reference."""

import argparse
import json
from pathlib import Path
from statistics import mean


def setup(path):
    with path.open() as f:
        return json.loads(f.readline())


def estimate(geometry, shape, frontier, observations):
    g, s = setup(geometry), setup(shape)
    actual = json.loads(frontier.read_text())
    o = setup(observations)
    if len({g["revision"],s["revision"],actual["revision"],o["revision"]})!=1:
        raise ValueError("measurements use different weights")
    core, head, kv = g["core_matrix_bytes"],g["head_bytes"],g["kv_bytes_per_loop_per_position"]
    loops, layers, length = 4,24,32768
    d, ffn = s["d"],s["ffn"]
    attn = layers*2*4*d*d
    mlp = layers*2*3*d*ffn
    if attn+mlp!=core or layers*4*d!=kv:
        raise ValueError("matrix or history dimensions differ from E028")
    prefix = o["prefix"]
    if prefix+64!=length:
        raise ValueError("unexpected timing panel")
    # E043 always gathers the initial 16 tokens and the latest complete/current 16-token cells.
    near = mean(16+pos-(pos//16-1)*16+1 for pos in range(prefix,length-1))
    directory = length*kv//2//8
    full = head+loops*(core+length*kv)
    raw = (4096+near)*kv
    reference = head+loops*(core+raw)+directory
    cases = {
        "shared4096":reference,
        "shared2560":head+loops*(core+(2560+near)*kv)+directory,
        "shared1024":head+loops*(core+(1024+near)*kv)+directory,
        "four_core_zero_attention_bytes":head+loops*core,
        "four_core_no_index_keep_4096":head+loops*(core+raw),
        "reuse_two_of_four_ffn_keep_attention":reference-2*mlp,
        "reuse_three_of_four_ffn_keep_attention":reference-3*mlp,
        "two_real_core_with_shared4096":head+2*(core+raw)+directory,
    }
    observed = {}
    for name,b in actual["books"].items():
        arms = b["results"]
        base = arms["shared4096"]["median_ms"]
        observed[name] = dict(median_full4=arms["full4"]["median_ms"],median_shared4096=base,
                              speed_to_2560=base/arms["shared2560"]["median_ms"],
                              speed_to_1024=base/arms["shared1024"]["median_ms"],
                              extra_ms_at_1_5_vs_dense=arms["full4"]["median_ms"]/1.5-base,
                              limit_ms_at_1_3_vs_shared=base/1.3)
    return dict(revision=g["revision"],length=length,common_tokens_mean=near,
                assumption="BF16 B=1, one read per matrix and used KV, 8-token block mean K, "
                "one full head, no activation, allocation, launch or layout costs; payload ratios only",
                full_bytes=full,reference_bytes=reference,per_loop_attention_matrices=attn,
                per_loop_ffn_matrices=mlp,per_loop_kv_all=kv*length,
                per_loop_kv_used=raw,first_loop_key_directory=directory,head_bytes=head,
                ffn_fraction_core=mlp/core,
                scenarios={k:dict(bytes=v,relative_to_dense=full/v,relative_to_shared4096=reference/v)
                           for k,v in cases.items()},measured=observed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("geometry","shape","frontier","observations"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(estimate(a.geometry,a.shape,a.frontier,a.observations),indent=2))
