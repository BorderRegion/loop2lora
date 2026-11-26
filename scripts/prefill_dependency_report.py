"""Independently verify saved dependency masks and count the corresponding model operations."""

import argparse
import base64
from itertools import product
import json
from pathlib import Path
import zlib


def allowed_count(position, remote_tokens):
    first_local = max(16, (position // 16 - 1) * 16)
    sink = min(position + 1, 16)
    local = max(0, position + 1 - first_local)
    return sink + local + min(remote_tokens, first_local - 16)


def demanded_pairs(mask, counts):
    return sum(count for pos, count in enumerate(counts)
               if mask[pos // 8] & (1 << (pos % 8)))


def verify_trace(row, setup, head_bytes):
    n, width, suffix = row["length"], row["remote_tokens"], row["suffix"]
    d, h, f = setup["d"], setup["heads"], setup["ffn"]
    layers = len(setup["layers"])
    query_flops = 4*d*d + 6*d*f
    head_kv_flops = 4*d*(d//h)
    projection_flops = query_flops + head_kv_flops*h
    counts = [allowed_count(position, width) for position in range(n)]
    one_sparse = n*projection_flops + 4*d*sum(counts)
    first_loop = 24*(n*projection_flops + 2*d*n*(n+1))
    fixed = first_loop + head_bytes*suffix  # bf16 head size equals its MAC FLOPs per row
    full = fixed + 72*one_sparse
    previous = ((1 << suffix)-1) << (n-suffix)
    evaluated = 0
    frontier = []
    if [s["layer"] for s in row["steps"]] != setup["layers"][::-1]:
        raise ValueError("missing stage")
    for step in row["steps"]:
        mask = zlib.decompress(base64.b64decode(step["previous_bitmap"], validate=True))
        if len(mask) != n//8:
            raise ValueError("wrong bitmap length")
        current = int.from_bytes(mask, "little")
        union = current.bit_count()
        demanded = previous.bit_count()
        heads = step["kv_rows_by_head"]
        if (step["output_rows"] != demanded or step["previous_rows"] != union
                or (current & previous) != previous or len(heads) != h
                or not all(demanded <= k <= union for k in heads) or sum(heads) < union):
            raise ValueError("saved graph row counts do not match")
        active = previous.to_bytes(n//8, "little")
        evaluated += query_flops*demanded + head_kv_flops*sum(heads) + 4*d*demanded_pairs(active, counts)
        previous = current
        frontier.append(union)
    floor = projection_flops*frontier[-1] + 4*d*demanded_pairs(mask, counts)
    mandatory = fixed + evaluated + (72-layers)*floor
    full_earlier = fixed + evaluated + (72-layers)*one_sparse
    if (full,mandatory,full_earlier) != (row["native_sparse_flops"],row["mandatory_flops"],row["full_earlier_flops"]):
        raise ValueError("independent operation counts disagree")
    if (full/full_earlier,full/mandatory) != (row["op_ratio_lower"],row["op_ratio_upper"]):
        raise ValueError("operation ratios disagree")
    return dict(book=row["i"],length=n,remote_tokens=width,suffix=suffix,frontier=frontier,
                op_ratio_lower=full/full_earlier,op_ratio_upper=full/mandatory)


def main(raw, geometry):
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    setup = rows[0]
    if rows[-1]["kind"] != "complete" or setup["revision"] != geometry["revision"]:
        raise ValueError("incomplete run or changed checkpoint")
    checks = [r for r in rows if r["kind"] == "check"]
    if len(checks) != 1 or not checks[0]["enumerated_union"] or not checks[0]["native_max_kl"] < .005:
        raise ValueError("missing native or enumeration cross-check")
    documents = {r["i"]:r["name"] for r in rows if r["kind"] == "document"}
    seconds = {r["i"]:r["seconds"] for r in rows if r["kind"] == "document_complete"}
    if set(documents) != set(seconds) or len(seconds) not in (1,2):
        raise ValueError("unfinished document")
    traces = [verify_trace(r,setup,geometry["head_bytes"]) for r in rows if r["kind"] == "trace"]
    cases = [(t["book"],t["length"],t["remote_tokens"],t["suffix"]) for t in traces]
    if sorted(cases) != sorted(product(documents,(4096,8192,32768),(16,512),(1,16))):
        raise ValueError("duplicate or missing trace")
    return dict(documents=documents,seconds=seconds,total_seconds=rows[-1]["seconds"],
                native_max_kl=checks[0]["native_max_kl"],cases=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("geometry",type=Path)
    args = parser.parse_args()
    geometry = json.loads(args.geometry.read_text().splitlines()[0])
    print(json.dumps(main(args.raw,geometry),indent=2))
