"""Screen full-width, two-plane recurrent weights and online residual-product interpolation."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step


ANCHORS = (1, 3, 7, 12)
GROUP = 128


def normal_codebook(bits):
    """Positive half of the minimum-MSE scalar quantizer for a standard normal."""
    levels = [(.5 + j) * 3 / 2**(bits-1) for j in range(2**(bits-1))]
    for _ in range(160):
        bounds = [0.] + [(a+b)/2 for a, b in zip(levels, levels[1:])] + [math.inf]
        levels = [(math.exp(-a*a/2) - math.exp(-b*b/2)) /
                  (math.sqrt(math.pi/2) * (math.erf(b/math.sqrt(2)) - math.erf(a/math.sqrt(2))))
                  for a, b in zip(bounds, bounds[1:])]
    return levels


def round_grouped(w, levels):
    rows, cols = w.shape
    groups = (cols + GROUP-1) // GROUP
    padded = F.pad(w.float(), (0, groups*GROUP-cols)).reshape(rows, groups, GROUP)
    ss = padded.square().sum(-1, keepdim=True)
    ss[:, :-1] /= GROUP
    ss[:, -1] /= cols - (groups-1)*GROUP
    scale = ss.sqrt().half().float().clamp_min(1e-12)
    u = padded / scale
    mag = u.abs()
    z = torch.full_like(u, levels[0])
    for a, b in zip(levels, levels[1:]):
        z += (mag >= (a+b)/2).float() * (b-a)
    signed = torch.where(u < 0, -z, z)
    return (signed * scale).reshape(rows, -1)[:, :cols].to(w.dtype).contiguous()


class WeightPlanes:
    def __init__(self, module, codebooks):
        self.module = module
        w = module.weight
        if module.bias is not None:
            raise ValueError("expected the frozen Huginn bias-free projection")
        self.banks = {name: torch.empty_like(w) for name in ("q2", "q3", "q4", "error")}
        for start in range(0, w.shape[0], 128):
            sl = slice(start, start + 128)
            for bits, levels in codebooks.items():
                self.banks["q" + str(bits)][sl] = round_grouped(w[sl], levels)
            residual = (w[sl].float() - self.banks["q2"][sl].float()).to(w.dtype)
            self.banks["error"][sl] = round_grouped(residual, codebooks[2])
        self.reset("q2")

    def reset(self, mode):
        self.mode = mode
        self.directions = []
        self.last_error = None

    def save_anchor(self, x, corr):
        if self.mode == "hold":
            self.last_error = corr
            return
        if self.mode not in ("span1", "span2"):
            return
        xf, yf = x.float(), corr.float()
        scale = xf.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()
        u, v = xf * scale, yf * scale
        basis = [(u, v)]
        if self.mode == "span2" and self.directions:
            p, q = self.directions[0]
            dot = (p * u).mean(-1, keepdim=True)
            ortho = p - dot * u
            norm = ortho.square().mean(-1, keepdim=True)
            # Skip near-dependent rows instead of amplifying bfloat16 matmul noise.
            inv = torch.where(norm > 1e-4, norm.clamp_min(1e-4).rsqrt(), 0.)
            basis.append((ortho * inv, (q - dot * v) * inv))
        self.directions = basis

    def __call__(self, x):
        mode = self.mode
        if mode in ("q2", "q3", "q4"):
            return F.linear(x, self.banks[mode])
        base = F.linear(x, self.banks["q2"])
        if mode == "full_planes" or self.depth in ANCHORS:
            corr = F.linear(x, self.banks["error"])
            self.save_anchor(x, corr)
            return (base.float() + corr.float()).to(x.dtype)
        if mode == "refresh":
            return base
        if mode == "hold":
            return (base.float() + self.last_error.float()).to(x.dtype)
        y = base.float()
        for u, v in self.directions:
            y += (x.float() * u).mean(-1, keepdim=True) * v
        return y.to(x.dtype)


def build(model):
    codebooks = {b: normal_codebook(b) for b in (2, 3, 4)}
    planes = []
    for block in model.transformer.core_block:
        for module in (block.attn.Wqkv, block.attn.proj, block.mlp.fc, block.mlp.proj):
            planes.append(WeightPlanes(module, codebooks))
    return codebooks, planes


@torch.inference_mode()
def main(args):
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("incomplete panel")
    test = [r["i"] for r in panel if r.get("partition") == "evaluation"]
    pos = torch.arange(panel[0]["length"], device=args.device)
    freqs = model.freqs_cis.index_select(1, pos)
    start = perf_counter()
    codebooks, planes = build(model)
    print("quantized the sixteen recurrent matrices", flush=True)
    with ExitStack() as stack, args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        for plane in planes:
            stack.enter_context(patch.object(plane.module, "forward", plane))
        sizes = [p.module.weight.shape for p in planes]
        nweights = sum(n*m for n, m in sizes)
        ngroups = sum(n*((m+GROUP-1)//GROUP) for n, m in sizes)
        write(kind="setup", anchors=ANCHORS, group=GROUP, weights=nweights, nscales_per_bank=ngroups,
              bits_per_scale=16, codebooks=codebooks, weight_planes="BF16 arithmetic emulation")
        for i in test:
            row = read_row(args.scratch, i)
            e = row["e"][None].to(pos.device)
            labels = row["ids"][1:].to(pos.device)
            h0 = initial(model, e, panel[0]["seed"] + i)
            teacher = model.predict_from_latents(row["h16"][None].to(pos.device), position_ids=pos).logits.log_softmax(-1)
            for mode in ("q2", "q3", "q4", "full_planes", "refresh", "hold", "span1", "span2"):
                for p in planes:
                    p.reset(mode)
                h = h0
                for depth in range(1, 17):
                    for p in planes:
                        p.depth = depth
                    h = step(model, h, e, freqs, depth)
                logq = model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
                write(kind="article", i=i, arm=mode, **metrics(logq, teacher, labels))
            if (i + 1) % 4 == 0:
                print(f"scored through document {i}", flush=True)
        write(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
