"""Decompose true across-loop attention motion under fixed K/V, fixed routing, or moving values."""

import argparse
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from evaluate import read_row
from huginn_runtime import initial, load_model, step


class Readout:
    def __init__(self, model, mask):
        self.layers = model.transformer.core_block
        self.mask = mask
        self.anchor = {}
        self.next_attention = F.scaled_dot_product_attention

    def weights(self, q, k):
        s = (q @ k.transpose(-2, -1)) / sqrt(q.shape[-1])
        return s.masked_fill(self.mask, -torch.inf).softmax(-1)

    def observe(self, q, k, v, *args, **kwargs):
        y = self.next_attention(q, k, v, *args, **kwargs)
        l = self.layer
        self.layer += 1
        if self.depth not in (4, 6, 8, 10, 12, 14, 16):
            return y
        q, k, v = q.float(), k.float(), v.float()
        p = self.weights(q, k)
        target = p @ v
        if l in self.anchor:
            a, qa, ka, va, pa, baseline = self.anchor[l]
            dq = q - qa
            ds = (dq @ ka.transpose(-2, -1)) / sqrt(q.shape[-1])
            dp = pa * (ds - (pa * ds).sum(-1, keepdim=True))
            frozen_kv = self.weights(q, ka) @ va
            arms = {"frozen": baseline, "query": frozen_kv, "query_linear": baseline + dp @ va,
                    "routing": p @ va, "value": pa @ v,
                    "routing_plus_value": p @ va + pa @ v - baseline, "native_numeric": y.float()}

            def energy(guess):
                diff = (target - guess).transpose(1, 2).reshape(1, target.shape[-2], -1)
                projected = self.layers[l].attn.proj(diff.to(y.dtype))
                return projected.float().square().sum()
            vals = torch.stack([energy(guess) for guess in arms.values()]).tolist()
            self.write(kind="probe", i=self.article, layer=l, anchor=a, gap=self.depth-a,
                       squared_error=dict(zip(arms, vals)))
        if self.depth in (4, 8, 12):
            self.anchor[l] = self.depth, q, k, v, p, target
        return y


@torch.inference_mode()
def main(args):
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("unfinished reference panel")
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    probe = Readout(model, (pos[None, :] > pos[:, None]))
    begin = perf_counter()
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        probe.write = write
        write(kind="setup", anchors=[4, 8, 12], gaps=[2, 4], metric="W_O projected squared error")
        for i in [r["i"] for r in panel if r.get("partition") == "evaluation"]:
            row = read_row(args.scratch, i)
            e = row["e"][None].to(args.device)
            h = initial(model, e, panel[0]["seed"]+i)
            probe.article, probe.anchor = i, {}
            with patch.object(F, "scaled_dot_product_attention", probe.observe):
                for t in range(1, 17):
                    probe.depth, probe.layer = t, 0
                    h = step(model, h, e, freq, t)
                    if probe.layer != len(probe.layers):
                        raise RuntimeError("attention capture count mismatch")
            if not torch.equal(h[0].cpu(), row["h16"]):
                raise RuntimeError("capturing changed the teacher orbit")
        write(kind="complete", seconds=perf_counter()-begin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
