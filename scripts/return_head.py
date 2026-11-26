"""Distill the missing terminal recurrence through Huginn's unchanged coda."""

import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import load_model


class ReturnHead(nn.Module):
    def __init__(self, arm, scale_h, scale_d, scale_y):
        super().__init__()
        self.arm = arm
        d = scale_h.numel()
        r = 64 if arm == "plain" else 48
        self.down = nn.Linear(2*d, r, bias=False)
        self.up = nn.Linear(r, d if arm == "plain" else 2*d, bias=False)
        nn.init.zeros_(self.up.weight)
        self.bias = nn.Parameter(torch.zeros(d))
        self.register_buffer("scale_h", scale_h)
        self.register_buffer("scale_d", scale_d)
        self.register_buffer("scale_y", scale_y)

    def forward(self, h4, h8):
        h = h8.float()
        anchor = h / self.scale_h
        secant = (h - h4.float()) / self.scale_d
        z = F.silu(self.down(torch.cat((anchor, secant), dim=-1)))
        out = self.up(z)
        if self.arm != "plain":
            a, b = out.chunk(2, dim=-1)
            out = a + b * (secant if self.arm == "secant_gate" else anchor)
        return (h + self.scale_y * (out + self.bias)).to(h8.dtype)


def coda(model, latent, freq):
    # Upstream's inference helper uses no_grad. Apply the same frozen layers, allowing dLoss/dLatent.
    h = model.transformer.ln_f(latent)
    for idx, block in enumerate(model.transformer.coda, 1):
        h = block(h, freq, torch.tensor(-idx), None, None)
    return model.lm_head(model.transformer.ln_f(h)).float()


def calibration_scales(rows, ids):
    def rms(tensors):
        return torch.cat(tensors).square().mean(0).sqrt().clamp_min(.03)
    return (rms([rows[i]["h8"].float() for i in ids]),
            rms([rows[i]["h8"].float()-rows[i]["h4"].float() for i in ids]),
            rms([rows[i]["h16"].float()-rows[i]["h8"].float() for i in ids]))


def main(args):
    torch.set_num_threads(6)
    manifest = [json.loads(l) for l in args.panel.read_text().splitlines()]
    train = [r["i"] for r in manifest if r.get("partition") == "calibration"]
    test = [r["i"] for r in manifest if r.get("partition") == "evaluation"]
    rows = {i: {k: v for k,v in read_row(args.scratch, i).items() if k in ("h4","h8","h16","ids")}
            for i in train + test}
    model, _ = load_model(args.assets / "huginn", args.device)
    model.requires_grad_(False)
    scales = calibration_scales(rows, train)
    pos = torch.arange(manifest[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    teachers = {}
    with torch.no_grad():
        for i, row in rows.items():
            teachers[i] = coda(model, row["h16"][None].to(args.device), freq).log_softmax(-1).cpu()
    with args.output.open("x", buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r, allow_nan=False) + "\n")
        write(kind="setup", epochs=args.epochs, lr=args.lr, batch=2, train=len(train), evaluation=len(test))
        started = time.perf_counter()
        for arm in ("skip", "plain", "state_gate", "secant_gate"):
            torch.manual_seed(973)
            head = ReturnHead("plain" if arm == "skip" else arm, *scales).to(args.device)
            if arm != "skip":
                opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01, foreach=False)
                for epoch in range(args.epochs):
                    order = list(train)
                    random.Random(190 + epoch).shuffle(order)
                    losses = []
                    for j in range(0, len(order), 2):
                        batch = order[j:j+2]
                        h4, h8 = [torch.stack([rows[i][key] for i in batch]).to(args.device) for key in ("h4","h8")]
                        teacher = torch.cat([teachers[i] for i in batch]).to(args.device)
                        pred = coda(model, head(h4, h8), freq).log_softmax(-1)
                        loss = (teacher.exp() * (teacher-pred)).sum(-1).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(head.parameters(), 1.)
                        opt.step()
                        losses.append(loss.item())
                    write(kind="train", arm=arm, epoch=epoch+1, kl=sum(losses)/len(losses))
                torch.save(head.state_dict(), args.scratch.parent / f"return-{arm}.pt")
            with torch.no_grad():
                for i in test:
                    h4, h8 = [rows[i][k][None].to(args.device) for k in ("h4","h8")]
                    h = h8 if arm == "skip" else head(h4, h8)
                    pred = coda(model, h, freq).log_softmax(-1)
                    write(kind="article", arm=arm, i=i,
                          **metrics(pred, teachers[i].to(args.device), rows[i]["ids"][1:].to(args.device)))
            print(f"evaluated {arm}", flush=True)
        write(kind="complete", seconds=time.perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=.0015)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
