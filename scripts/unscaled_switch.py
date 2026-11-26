"""Compare equal-code-bit schedules, then check a locked rule on a separate corpus."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step
from weight_span import ANCHORS, GROUP, normal_codebook, round_grouped


DEPTHS = {"q3_16": 16, "q4_16": 16, "q4_10": 10, "q3_13": 13}
SCHEDULES = ("early", "late", "stagger")


class DirectSwitch:
    def __init__(self, linear, block, books):
        self.module, self.block = linear, block
        self.banks = {}
        for bits, levels in books.items():
            bank = torch.empty_like(linear.weight)
            for i in range(0, bank.shape[0], 256):
                bank[i:i+256] = round_grouped(linear.weight[i:i+256], levels)
            self.banks[bits] = bank
        self.x0 = self.y0 = None

    def __call__(self, x):
        if self.mode in DEPTHS:
            return F.linear(x, self.banks[int(self.mode[1])])
        if self.mode == "stagger":
            anchors = (1, 3+self.block, 7+self.block, 12+self.block)
        elif self.mode == "late":
            anchors = (1, 5, 9, 14)
        else:
            anchors = ANCHORS
        return self.from_anchor(x, anchors, 2, direct=self.mode == "switch")

    def from_anchor(self, x, anchors, low_bits, direct=False):
        if self.depth in anchors:
            self.x0 = x
            self.y0 = F.linear(x, self.banks[4])
            return self.y0
        if direct:
            return F.linear(x, self.banks[low_bits])
        delta = (x.float() - self.x0.float()).to(x.dtype)
        return (self.y0.float() + F.linear(delta, self.banks[low_bits]).float()).to(x.dtype)


def score(model, layers, modes, e, h0, target, labels, pos, freq, write, i, corpus):
    scores = {}
    teacher = model.predict_from_latents(target, position_ids=pos).logits.log_softmax(-1)
    for mode in modes:
        h = h0
        for layer in layers:
            layer.mode = mode
        for t in range(1, DEPTHS.get(mode, 16)+1):
            for layer in layers:
                layer.depth = t
            h = step(model, h, e, freq, t)
        pred = model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
        vals = metrics(pred, teacher, labels)
        write(kind="article", i=i, corpus=corpus, arm=mode, **vals)
        scores[mode] = vals["kl"]
    return scores


@torch.inference_mode()
def main(args):
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("unfinished panel")
    levels = {b: normal_codebook(b) for b in (2, 3, 4)}
    layers = [DirectSwitch(m, l, levels) for l, block in enumerate(model.transformer.core_block)
              for m in (block.attn.Wqkv, block.attn.proj, block.mlp.fc, block.mlp.proj)]
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    started = perf_counter()
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        def install(stack):
            for layer in layers:
                stack.enter_context(patch.object(layer.module, "forward", layer))
        modes = list(DEPTHS) + ["switch", *SCHEDULES]
        write(kind="setup", group=GROUP, anchors=ANCHORS, codebooks=levels, modes=modes)
        results = []
        with ExitStack() as stack:
            install(stack)
            for i in [d["i"] for d in panel if d.get("partition") == "evaluation"]:
                row = read_row(args.scratch, i)
                e = row["e"][None].to(pos.device)
                h0 = initial(model, e, panel[0]["seed"]+i)
                results.append(score(model, layers, modes, e, h0, row["h16"][None].to(pos.device),
                                     row["ids"][1:].to(pos.device), pos, freq, write, i, "wiki"))
        avg = {mode: mean(v[mode] for v in results) for mode in modes}
        chosen = min(SCHEDULES, key=avg.get)
        proceed = avg[chosen] < avg["q3_16"] and avg[chosen] <= 1.05*avg["q4_10"]
        write(kind="selection", chosen=chosen, proceed=proceed, means=avg)
        print("locked", chosen, avg[chosen], "independent panel", proceed, flush=True)
        if proceed:
            records = json.loads(args.books.read_text())["records"]
            pos = torch.arange(256, device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            for j, row in enumerate(records):
                ids = torch.tensor(row["tokens"][:257])
                if len(ids) != 257:
                    raise ValueError("short PG-19 record")
                write(kind="book", i=j, id=row["id"], source_sha256=row["sha256"], token_start=row["token_start"],
                      selected_sha256=hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest())
                ids = ids.to(pos.device)
                e, _ = model.embed_inputs(ids[None,:-1], position_ids=pos)
                h0 = initial(model, e, 610211+j)
                target = h0
                for depth in range(1, 17):
                    target = step(model, target, e, freq, depth)
                with ExitStack() as stack:
                    install(stack)
                    score(model, layers, [*DEPTHS, chosen], e, h0, target, ids[1:], pos, freq, write, j, "pg19")
        write(kind="complete", seconds=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "books", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
