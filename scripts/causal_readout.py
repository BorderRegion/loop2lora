"""Separate past routing changes and value changes, then test which future motion is predictable."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from attention_readout import Readout
from evaluate import read_row
from huginn_runtime import initial, load_model, step


class Trend(Readout):
    def __init__(self, model, pos):
        super().__init__(model, pos[None, :] > pos[:, None])
        self.stats, self.params = {}, {}
        self.pos_count = (pos+1).reshape(1, 1, -1, 1)

    def observe(self, q, k, v, *args, **kwargs):
        native = self.next_attention(q, k, v, *args, **kwargs)
        l, t = self.layer, self.depth
        self.layer += 1
        p = self.weights(q.float(), k.float())
        v = v.float()
        current = p @ v
        if l in self.anchor:
            a, base, x = self.anchor[l]
            if t-a in (2, 4):
                key = (l, a, t-a)
                y = current-base
                if self.calibrating:
                    data = x[0].flatten(1, 2)
                    target = y[0].flatten(1, 2).unsqueeze(-1)
                    xx = data.transpose(1, 2).bmm(data)
                    xy = data.transpose(1, 2).bmm(target)
                    if key not in self.stats:
                        self.stats[key] = (xx, xy)
                    else:
                        self.stats[key][0].add_(xx)
                        self.stats[key][1].add_(xy)
                else:
                    def energy(err):
                        flat = err.transpose(1, 2).reshape(1, err.shape[-2], -1)
                        return self.layers[l].attn.proj(flat.to(native.dtype)).float().square().sum()
                    values = {"frozen": energy(y)}
                    for arm, coef in self.params[key].items():
                        change = (x * coef[None, :, None, None, :]).sum(-1)
                        values[arm] = energy(y-change)
                    es = torch.stack(list(values.values())).tolist()
                    self.write(kind="probe", i=self.article, layer=l, anchor=a, gap=t-a,
                               squared_error=dict(zip(values, es)))
        if l in self.previous:
            prev_p, prev_v = self.previous[l]
            route = (p-prev_p) @ prev_v
            value = p @ (v-prev_v)
            if t in (4, 8, 12):
                old_r, old_v = self.last_changes[l]
                x = torch.stack((route, value, old_r, old_v, p @ route, p @ value,
                                 route.cumsum(-2)/self.pos_count, value.cumsum(-2)/self.pos_count), dim=-1)
                self.anchor[l] = t, current, x
            self.last_changes[l] = route, value
        self.previous[l] = p, v
        return native

    def solve(self, device):
        eye = torch.eye(8, dtype=torch.float64)
        time_map = torch.stack((eye[:, 0]+eye[:, 1], eye[:, 2]+eye[:, 3]), dim=1)
        paths = {"time": time_map, "split": eye[:, :4], "graph": eye[:, :6],
                 "prefix_mean": eye[:, [0, 1, 2, 3, 6, 7]]}
        saved = {}
        for key, (xx, xy) in self.stats.items():
            gram, rhs = xx.cpu().double(), xy.cpu().double()
            coefs = {}
            for name, transform in paths.items():
                a = transform.T @ gram @ transform
                diag = a.diagonal(dim1=-2, dim2=-1)
                floor = diag.mean(-1, keepdim=True).clamp_min(1e-10)*1e-6
                fit = torch.linalg.solve(a+torch.diag_embed(.01*torch.maximum(diag, floor)), transform.T @ rhs)
                coefs[name] = (transform @ fit).squeeze(-1).float()
            saved[key] = coefs
            self.params[key] = {name: vals.to(device) for name, vals in coefs.items()}
        return saved


@torch.inference_mode()
def main(args):
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("unfinished reference panel")
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    probe = Trend(model, pos)
    started = perf_counter()
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        probe.write = write
        write(kind="setup", anchors=[4, 8, 12], gaps=[2, 4], features=8, ridge=.01)
        for partition in ("calibration", "evaluation"):
            probe.calibrating = partition == "calibration"
            if not probe.calibrating:
                torch.save(probe.solve(args.device), args.params)
            for i in [r["i"] for r in panel if r.get("partition") == partition]:
                e = read_row(args.scratch, i)["e"][None].to(args.device)
                h = initial(model, e, panel[0]["seed"]+i)
                probe.article, probe.anchor, probe.previous, probe.last_changes = i, {}, {}, {}
                with patch.object(F, "scaled_dot_product_attention", probe.observe):
                    for t in range(1, 17):
                        probe.depth, probe.layer = t, 0
                        h = step(model, h, e, freq, t)
                        if probe.layer != len(probe.layers):
                            raise RuntimeError("attention capture count mismatch")
            print("completed", partition, flush=True)
        write(kind="complete", seconds=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "params", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
