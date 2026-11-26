"""Identify the next genuine update from the current update, then test the closed loop."""

import argparse
import json
from pathlib import Path
import time

import torch

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step


def grouped(x, width):
    return x.reshape(-1, x.shape[-1] // width, width).transpose(0, 1).contiguous()


def identify(model, args, train, freq, w, width=32):
    dim = w.numel()
    gram = torch.zeros(dim // width, width, width, device=w.device)
    cross = torch.zeros_like(gram)
    target_ss = torch.zeros((), device=w.device)
    for i in train:
        row = read_row(args.scratch, i)
        e = row["e"][None].to(w.device)
        h = row["h2"][None].to(w.device)
        for depth in range(3, 15):
            new = step(model, h, e, freq, depth)
            change = grouped((new.float() - h.float()) / w, width)
            if depth % 2:
                x = change
            else:
                gram.baddbmm_(x.transpose(1, 2), x)
                cross.baddbmm_(x.transpose(1, 2), change)
                target_ss += change.square().sum()
            h = new
    gram, cross = gram.cpu().double(), cross.cpu().double()
    diag = gram.diagonal(dim1=-2, dim2=-1)
    cov = cross.diagonal(dim1=-2, dim2=-1)
    ridge = .01 * diag.mean(dim=1)[:, None, None] * torch.eye(width)
    gains = {"scalar": cov.sum() / diag.sum(), "channel": (cov / diag).flatten(),
             "block": torch.linalg.solve(gram + ridge, cross)}
    energy = float(target_ss)
    explained = {}
    for name, value in gains.items():
        if name == "scalar":
            m = (torch.eye(width) * value).expand_as(gram).double()
        elif name == "channel":
            m = torch.diag_embed(value.reshape(-1, width))
        else:
            m = value
        explained[name] = float((2 * (m * cross).sum() - (m * (gram @ m)).sum()) / energy)
    return {k: v.float() for k, v in gains.items()}, explained


def advance(h, new, mode, project, prev, w, gains):
    raw = new.float() - h.float()
    if mode == "taps":
        persistent = (prev + raw).square().mean(-1, keepdim=True)
        fluctuation = (prev - raw).square().mean(-1, keepdim=True)
        delta = (.275 * (persistent - 1.5 * fluctuation) /
                 (persistent + 1.5 * fluctuation + 1e-8)).clamp(-.2, .2)
        candidate = new.float() + delta * raw
    else:
        if mode == "block":
            width = gains[mode].shape[-1]
            transformed = grouped(raw / w, width).bmm(gains[mode])
            extra = transformed.transpose(0, 1).reshape_as(raw) * w
        else:
            extra = raw * gains[mode]
        candidate = new.float() + extra
    if project:
        source = (new.float() / w).square().mean(-1, keepdim=True)
        dest = (candidate / w).square().mean(-1, keepdim=True)
        candidate *= (source / dest.clamp_min(1e-12)).sqrt()
    return candidate.to(new.dtype), raw


@torch.inference_mode()
def main(args):
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(x) for x in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("incomplete reference panel")
    train = [d["i"] for d in panel if d.get("partition") == "calibration"]
    test = [d["i"] for d in panel if d.get("partition") == "evaluation"]
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    w = model.transformer.core_block[-1].norm_4.weight.float()
    if w.abs().min().item() == 0:
        raise ValueError("RMS boundary has a zero coordinate")
    started = time.perf_counter()
    params, explained = identify(model, args, train, freq, w)
    torch.save(params, args.weights)
    gains = {k: v.to(w.device) for k, v in params.items()}
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        write(kind="setup", calibration=len(train), model="huginn-0125",
              depth_pairs=[3, 5, 7, 9, 11, 13], ridge=.01, scalar=float(params["scalar"]),
              train_next_residual_explained=explained, abs_w_range=[float(w.abs().min()), float(w.abs().max())])
        for i in test:
            row = {k: v.to(w.device) for k, v in read_row(args.scratch, i).items()}
            e = row["e"][None]
            teacher = model.predict_from_latents(row["h16"][None], position_ids=pos).logits.log_softmax(-1)

            def score(name, h):
                logq = model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
                write(kind="article", i=i, arm=name, **metrics(logq, teacher, row["ids"][1:]))

            h = row["h2"][None]
            for t in range(3, 13):
                h = step(model, h, e, freq, t)
                if t == 8 and not torch.equal(h[0], row["h8"]):
                    raise ValueError("native eight differs from captured reference")
                if t in (8, 10, 12):
                    score("native" + str(t), h)
            for mode in ("taps", "scalar", "channel", "block"):
                for project in ((False,) if mode == "taps" else (False, True)):
                    h = row["h2"][None]
                    # Reconstruct the real second residual for the causal two-step controller.
                    prev = None
                    if mode == "taps":
                        h1 = step(model, initial(model, e, panel[0]["seed"] + i), e, freq, 1)
                        prev = h.float() - h1.float()
                    for t in range(3, 9):
                        new = step(model, h, e, freq, t)
                        h, prev = advance(h, new, mode, project, prev, w, gains)
                    score(mode + ("_project" if project else ""), h)
            if (i + 1) % 4 == 0:
                print(f"scored through document {i}", flush=True)
        write(kind="complete", seconds=time.perf_counter() - started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "weights", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
