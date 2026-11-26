"""Compare staggered differential precision to a fixed-weight depth frontier at 32 real calls."""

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
from unscaled_switch import DirectSwitch
from weight_span import normal_codebook


CHECKS = (10, 11, 12, 14, 16, 18, 20, 22, 24, 28, 32)


class FrontierLinear(DirectSwitch):
    def __call__(self, x):
        if self.mode == "fixed":
            return F.linear(x, self.banks[self.bits])
        anchors = (1, 3+self.block, 7+self.block, 14+self.block, 23+self.block)
        return self.from_anchor(x, anchors, self.bits)


def panel_rows(args, model, panel):
    for rec in panel:
        if rec.get("partition") == "evaluation":
            i = rec["i"]
            row = read_row(args.scratch, i)
            yield "wiki", i, row["ids"], row["e"][None], panel[0]["seed"]+i, row["h16"]
    for i, rec in enumerate(json.loads(args.books.read_text())["records"]):
        ids = torch.tensor(rec["tokens"][:257])
        pos = torch.arange(256, device=args.device)
        e, _ = model.embed_inputs(ids[None, :-1].to(args.device), position_ids=pos)
        yield "pg19", i, ids, e, 610211+i, None


@torch.inference_mode()
def main(args):
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete" or model.config.mean_recurrence != 32:
        raise ValueError("reference config or panel mismatch")
    books = {b: normal_codebook(b) for b in (1, 2, 3, 4)}
    layers = [FrontierLinear(m, l, books) for l, block in enumerate(model.transformer.core_block)
              for m in (block.attn.Wqkv, block.attn.proj, block.mlp.fc, block.mlp.proj)]
    start = perf_counter()
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        write(kind="setup", checks=CHECKS, codebooks=books, switches=[1, 2], anchors="1,3+l,7+l,14+l,23+l")
        for corpus, i, ids, e, seed, expected16 in panel_rows(args, model, panel):
            e = e.to(args.device)
            pos = torch.arange(e.shape[1], device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            labels = ids[1:].to(args.device)
            h0 = initial(model, e, seed)
            stored = {}
            h = h0
            for t in range(1, 33):
                h = step(model, h, e, freq, t)
                if t in (12, 16, 20, 24, 28, 32):
                    stored[t] = h
            if expected16 is not None and not torch.equal(stored[16][0].cpu(), expected16):
                raise ValueError("captured Huginn reference mismatch")

            def logits(h):
                return model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
            ref = {t: logits(stored[t]) for t in (16, 32)}

            def score(name, h, refs):
                q = logits(h)
                for t in refs:
                    write(kind="article", corpus=corpus+str(t), i=i, arm=name, **metrics(q, ref[t], labels))
            for t, h in stored.items():
                score("bf16_"+str(t), h, [32])
            with ExitStack() as stack:
                for layer in layers:
                    stack.enter_context(patch.object(layer.module, "forward", layer))
                for mode, bits in (("fixed", 4), ("fixed", 3), ("delta", 2), ("delta", 1)):
                    for layer in layers:
                        layer.mode, layer.bits = mode, bits
                    h = h0
                    for t in range(1, 33):
                        for layer in layers:
                            layer.depth = t
                        h = step(model, h, e, freq, t)
                        if mode == "fixed" and t in CHECKS:
                            refs = [16, 32] if bits == 4 and t in (10, 11, 12, 16) else [32]
                            score(f"q{bits}_{t}", h, refs)
                        if mode == "delta" and t == 32:
                            score(f"delta{bits}_32", h, [32])
            if (i+1) % 4 == 0:
                print(corpus, i, flush=True)
        write(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "books", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
