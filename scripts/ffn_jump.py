"""Calibrate and compare anchor-corrected, partial-width recurrent FFNs."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step


ANCHORS = {1, 2, 5, 9, 13, 16}
WHOLE = {1, 2, 3, 5, 7, 9, 11, 13, 16}


class Moments:
    def __init__(self, x, y):
        p, d = x.shape[-1], y.shape[-1]
        self.xx = x.new_zeros(p, p)
        self.xy = x.new_zeros(p, d)
        self.sx = x.new_zeros(p)
        self.sy = y.new_zeros(d)
        self.n = 0

    def add(self, x, y):
        self.xx.addmm_(x.T, x)
        self.xy.addmm_(x.T, y)
        self.sx.add_(x.sum(0))
        self.sy.add_(y.sum(0))
        self.n += len(x)

    def solve(self, base, center):
        gram, rhs = self.xx.cpu(), self.xy.cpu()
        if center:
            gram.addr_(self.sx.cpu(), self.sx.cpu(), alpha=-1 / self.n)
            rhs.addr_(self.sx.cpu(), self.sy.cpu(), alpha=-1 / self.n)
        ridge = .05 * gram.diagonal().clamp_min(gram.diagonal().mean() * 1e-6)
        gram.diagonal().add_(ridge)
        rhs.add_(ridge[:, None] * base.T.float().cpu())
        fitted = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
        return fitted.T.contiguous().to(base)


class PartialFFN:
    def __init__(self, model):
        self.layers = [b.mlp for b in model.transformer.core_block]
        self.original = [layer.forward for layer in self.layers]
        self.energy = [layer.fc.weight.new_zeros(layer.proj.weight.shape[1], dtype=torch.float32)
                       for layer in self.layers]
        self.selected, self.packed, self.weights = [], [], []
        self.stats = {}

    def install(self, stack):
        for l, layer in enumerate(self.layers):
            stack.enter_context(patch.object(layer, "forward", partial(self.forward, l)))

    def select(self, fraction):
        for l, layer in enumerate(self.layers):
            ff = layer.proj.weight.shape[1]
            score = self.energy[l] * layer.proj.weight.float().square().sum(0)
            ids = score.topk(round(ff*fraction)).indices.sort().values
            self.selected.append(ids)
            self.packed.append(layer.fc.weight.index_select(0, torch.cat((ids, ids + ff))).contiguous())
            self.weights.append({"raw": layer.proj.weight.index_select(1, ids).contiguous()})

    def fit(self):
        for l, weights in enumerate(self.weights):
            for kind in ("absolute", "delta"):
                moments = self.stats.pop((l, kind))
                weights[kind] = moments.solve(weights["raw"], center=(kind == "absolute"))

    def start(self, mode, article):
        self.mode, self.article, self.refs = mode, article, {}

    def forward(self, l, x):
        mode, t = self.mode, self.depth
        if mode == "native":
            return self.original[l](x)
        if mode == "whole":
            if t in WHOLE:
                self.refs[l] = self.original[l](x)
            return self.refs[l]
        layer = self.layers[l]
        if mode in ("energy", "collect") or t in ANCHORS:
            g, u = layer.fc(x).chunk(2, -1)
            acts = layer.nonlin(g) * u
            y = layer.proj(acts)
            if mode == "energy":
                self.energy[l].add_(acts.flatten(0,-2).float().square().sum(0))
                return y
            a = acts.index_select(-1, self.selected[l])
            if mode == "collect":
                if t in ANCHORS:
                    self.refs[l] = (a, y)
                else:
                    a0, y0 = self.refs[l]
                    subset = slice((self.article + t) % 2, None, 2)
                    v, target = a[0, subset].float(), y[0, subset].float()
                    for key, xx, yy in (("absolute", v, target),
                                        ("delta", v-a0[0, subset].float(), target-y0[0, subset].float())):
                        if (l, key) not in self.stats:
                            self.stats[l, key] = Moments(xx, yy)
                        self.stats[l, key].add(xx, yy)
                return y
            self.refs[l] = y.float() - F.linear(a, self.weights[l][mode]).float()
            return y
        g, u = F.linear(x, self.packed[l]).chunk(2, -1)
        skinny = F.linear(layer.nonlin(g) * u, self.weights[l][mode])
        return (self.refs[l] + skinny.float()).to(x.dtype)


def trajectory(model, runner, row, seed, article, mode, count, freq):
    e = row["e"][None].to(freq.device)
    h = initial(model, e, seed + article)
    runner.start(mode, article)
    for t in range(1, count + 1):
        runner.depth = t
        h = step(model, h, e, freq, t)
    return h


@torch.inference_mode()
def main(args):
    torch.set_num_threads(12)
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    train = [v["i"] for v in panel if v.get("partition") == "calibration"]
    test = [v["i"] for v in panel if v.get("partition") == "evaluation"]
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    seed = panel[0]["seed"]
    runner = PartialFFN(model)
    with ExitStack() as stack, args.output.open("x", buffering=1) as out:
        runner.install(stack)
        def write(**r):
            out.write(json.dumps(r, allow_nan=False) + "\n")
        start = time.perf_counter()
        write(kind="setup", fraction=args.fraction, anchors=sorted(ANCHORS), whole=sorted(WHOLE))
        for i in train[:4]:
            row = read_row(args.scratch, i)
            h = trajectory(model, runner, row, seed, i, "energy", 16, freq)
            err = (h[0].cpu() - row["h16"]).abs().max().item()
            write(kind="native_check", i=i, max_error=err)
            if err != 0:
                raise ValueError(f"teacher state differs by {err}")
        runner.select(args.fraction)
        for i in train:
            trajectory(model, runner, read_row(args.scratch, i), seed, i, "collect", 16, freq)
            if (i + 1) % 8 == 0:
                print(f"calibration {i+1}/{len(train)}", flush=True)
        write(kind="moments", observations=runner.stats[0,"delta"].n, seconds=time.perf_counter()-start)
        runner.fit()
        torch.save(dict(selected=[v.cpu() for v in runner.selected],
                        weights=[{k: v.cpu() for k,v in w.items() if k != "raw"} for w in runner.weights]), args.fit)
        for i in test:
            row = read_row(args.scratch, i)
            teacher = model.predict_from_latents(row["h16"][None].to(args.device),
                                                 position_ids=pos).logits.log_softmax(-1)
            for arm in ("native11", "whole", "raw", "absolute", "delta"):
                h = trajectory(model, runner, row, seed, i, "native" if arm == "native11" else arm,
                               11 if arm == "native11" else 16, freq)
                pred = model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
                write(kind="article", i=i, arm=arm, **metrics(pred, teacher, row["ids"][1:].to(args.device)))
        write(kind="complete", seconds=time.perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "fit", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fraction", type=float, default=.25)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
