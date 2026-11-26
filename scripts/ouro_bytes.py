"""Ideal single-request decode byte ratios using the measured Ouro matrix and KV sizes."""

import argparse
import json
from pathlib import Path


def estimate(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete" or rows[0]["dtype"] != "bfloat16":
        raise ValueError("expected a complete BF16 measurement")
    setup = rows[0]
    core = setup["core_matrix_bytes"]
    head = setup["head_bytes"]
    per_token = setup["kv_bytes_per_loop_per_position"]
    loops = max(setup["target_loops"])
    output = []
    for length in (512,4096,16384,32768,65536):
        for bits in (16,4,.5):
            history = length*per_token*bits/16
            fixed = head+loops*core
            total = fixed+loops*history
            output.append(dict(length=length,kv_payload_bits=bits,kv_payload_gib=loops*history/2**30,
                               four_loops_half_history_reads=total/(fixed+.5*loops*history),
                               four_loops_zero_history_reads=total/fixed,
                               two_loops_same_payload=total/(head+2*(core+history))))
    return dict(revision=setup["revision"],batch=1,weight_bits=16,core_bytes=core,head_bytes=head,
                kv_bf16_bytes_per_loop_per_position=per_token,bf16_crossover_length=core/per_token,
                assumptions="one weight and one history read per loop, single fixed output head, ideal payload only; excludes writes, metadata, workspaces, compute and dispatch",rows=output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(estimate(p.parse_args().raw),indent=2,allow_nan=False))
