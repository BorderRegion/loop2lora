"""Save the exact live portion of a selected checkpoint with two zero write matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from logit_direction import digest, read


def main(args):
    fit = read(args.fit)
    checksum = digest(args.checkpoint)
    selected = [r["sha"] for r in fit if r["kind"] == "selected"]
    if len(selected) != 4 or set(selected) != {checksum} or fit[0]["ridge_sha"] != checksum:
        raise ValueError("Training selected additional live parameters")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if any(state[k].count_nonzero() for k in ("decoder.weight","write.weight")):
        raise ValueError("Conditional branch is live")
    fields = {k: state[k].contiguous().view(torch.int16).numpy().view(np.uint16) for k in ("current","bias","scale")}
    with args.out.open("xb") as f:
        np.savez_compressed(f, **fields)
    with np.load(args.out, allow_pickle=False) as f:
        for k, v in fields.items():
            np.testing.assert_array_equal(f[k], v)
    print(json.dumps(dict(full_weight_sha=checksum, compact_sha=digest(args.out), grouped_bf16_bytes=sum(x.nbytes for x in fields.values()),
                          shapes={k:list(v.shape) for k,v in fields.items()}, fit_sha=digest(args.fit)), indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("fit","checkpoint","out"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
