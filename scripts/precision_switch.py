"""Alternate independent precision banks and evaluate differences from a paid anchor."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step
from weight_span import ANCHORS, GROUP, normal_codebook, round_grouped


class SwitchedLinear:
    def __init__(self, module, block):
        self.module, self.block = module, block
        self.moments = {k: module.weight.new_zeros(module.in_features, dtype=torch.float32)
                        for k in ("absolute", "innovation")}
        self.banks = {}
        self.scales = {}
        self.x0 = self.y0 = None

    def observe(self, module, inputs):
        x = inputs[0].float()
        self.moments["absolute"] += x.square().sum((0, 1))
        if self.depth in ANCHORS:
            self.x0 = x
        else:
            self.moments["innovation"] += (x - self.x0).square().sum((0, 1))

    def prepare(self, codebooks):
        self.x0 = None
        for name, stats in self.moments.items():
            # BF16 feature scales are also the scales actually used by the forward path.
            self.scales[name] = (stats / stats.mean()).clamp_min(1e-8).pow(.25).to(self.module.weight.dtype)
        w = self.module.weight
        for bits, kind in ((2, "plain"), (2, "absolute"), (2, "innovation"), (3, "absolute"), (4, "absolute")):
            bank = torch.empty_like(w)
            for start in range(0, w.shape[0], 256):
                s = slice(start, start+256)
                scaled = w[s].float()
                if kind != "plain":
                    scaled = scaled * self.scales[kind].float()
                bank[s] = round_grouped(scaled, codebooks[bits])
            self.banks[bits, kind] = bank

    def mul(self, x, bits, kind):
        if kind != "plain":
            x = (x.float() / self.scales[kind].float()).to(x.dtype)
        return F.linear(x, self.banks[bits, kind])

    def __call__(self, x):
        if self.mode in ("q2", "q3", "q4"):
            return self.mul(x, int(self.mode[1]), "absolute")
        if self.mode == "fixed_mixed":
            return self.mul(x, 3 if self.block in (0, 2) else 2, "absolute")
        if self.depth in ANCHORS:
            self.x0, self.y0 = x, self.mul(x, 4, "absolute")
            return self.y0
        if self.mode == "switch":
            return self.mul(x, 2, "absolute")
        dx = (x.float() - self.x0.float()).to(x.dtype)
        correction = self.mul(dx, 2, self.mode)
        return (self.y0.float() + correction.float()).to(x.dtype)


def calibrate(model, args, panel, layers, freq):
    train = [r["i"] for r in panel if r.get("partition") == "calibration"]
    with ExitStack() as stack:
        for layer in layers:
            hook = layer.module.register_forward_pre_hook(layer.observe)
            stack.callback(hook.remove)
        for i in train:
            row = read_row(args.scratch, i)
            e = row["e"][None].to(freq.device)
            h = initial(model, e, panel[0]["seed"]+i)
            for depth in range(1, 17):
                for layer in layers:
                    layer.depth = depth
                h = step(model, h, e, freq, depth)
            if i == train[0] and not torch.equal(h[0].cpu(), row["h16"]):
                raise RuntimeError("native reference mismatch")
    levels = {b: normal_codebook(b) for b in (2, 3, 4)}
    for layer in layers:
        layer.prepare(levels)
    return levels


@torch.inference_mode()
def main(args):
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("unfinished reference")
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    layers = [SwitchedLinear(mod, l) for l, block in enumerate(model.transformer.core_block)
              for mod in (block.attn.Wqkv, block.attn.proj, block.mlp.fc, block.mlp.proj)]
    started = perf_counter()
    levels = calibrate(model, args, panel, layers, freq)
    print("collected frozen trajectories and prepared independent quantizers", flush=True)
    torch.save([{k: v.cpu() for k, v in l.scales.items()} for l in layers], args.scales)
    modes = ("q2", "q3", "q4", "fixed_mixed", "switch", "plain", "absolute", "innovation")
    with ExitStack() as stack, args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        for layer in layers:
            stack.enter_context(patch.object(layer.module, "forward", layer))
        write(kind="setup", anchors=ANCHORS, group=GROUP, codebooks=levels, dtype="unpacked BF16 emulation")
        for i in [r["i"] for r in panel if r.get("partition") == "evaluation"]:
            row = read_row(args.scratch, i)
            e = row["e"][None].to(pos.device)
            labels = row["ids"][1:].to(pos.device)
            h0 = initial(model, e, panel[0]["seed"]+i)
            teacher = model.predict_from_latents(row["h16"][None].to(pos.device), position_ids=pos).logits.log_softmax(-1)
            for mode in modes:
                h = h0
                for layer in layers:
                    layer.mode = mode
                for depth in range(1, 17):
                    for layer in layers:
                        layer.depth = depth
                    h = step(model, h, e, freq, depth)
                logq = model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
                write(kind="article", i=i, arm=mode, **metrics(logq, teacher, labels))
            if (i+1) % 4 == 0:
                print(f"scored through document {i}", flush=True)
        write(kind="complete", seconds=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "scales", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
