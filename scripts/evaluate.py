"""Fit on one article partition and measure predictive recovery on the other."""

import argparse
import json
from pathlib import Path
import time

import torch

from fold import features, fit_orbit, predict_displacement
from huginn_runtime import load_model, step


def read_row(path, i):
    return torch.load(path / f"{i:04d}.pt", map_location="cpu", weights_only=True)


def row_features(row):
    return features(row["e"], row["h2"], row["h3"], row["h4"])


def metrics(logp, teacher, labels):
    nll = -logp.gather(-1, labels.reshape(1, -1, 1)).squeeze(-1)
    divergence = (teacher.exp() * (teacher - logp)).sum(-1)
    return dict(nll=nll.mean().item(), kl=divergence.mean().item(),
                top1=logp.argmax(-1).eq(teacher.argmax(-1)).float().mean().item())


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    panel = [json.loads(line) for line in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("capture not finalized")
    train = [r["i"] for r in panel if r.get("partition") == "calibration"]
    test = [r["i"] for r in panel if r.get("partition") == "evaluation"]
    if args.load:
        params = torch.load(args.params, map_location="cpu", weights_only=True)
    else:
        xs, ys = [], []
        for i in train:
            row = read_row(args.scratch, i)
            xs.append(row_features(row))
            ys.append(row["h12"].float() - row["h4"].float())
        params = fit_orbit(torch.cat(xs), torch.cat(ys))
        torch.save(params, args.params)
        del xs, ys
    params = {k: v.to(args.device) for k, v in params.items()}
    model, _ = load_model(args.assets / "huginn", args.device)
    pos = torch.arange(panel[0]["length"], device=args.device)
    freqs = model.freqs_cis.index_select(1, pos)
    with args.output.open("x", buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r, allow_nan=False) + "\n")
        write(kind="setup", train=len(train), evaluation=len(test), scalar=params["scalar"].tolist(),
              genuine_depth=8, teacher_depth=16, rank=params["basis"].shape[-1], loaded=args.load)
        started = time.perf_counter()
        for i in test:
            row = {k: v.to(args.device) for k, v in read_row(args.scratch, i).items()}
            embeds = row["e"][None]
            x = row_features(row)
            target = row["h12"].float() - row["h4"].float()
            displacement_energy = target.square().mean().item()
            teacher = model.predict_from_latents(row["h16"][None], position_ids=pos).logits.log_softmax(-1)
            for arm in ("teacher", "skip", "secant", "diagonal", "rank64", "oracle64"):
                mse = 0.
                if arm == "teacher":
                    output = teacher
                else:
                    if arm == "skip":
                        h = row["h8"][None]
                        mse = displacement_energy
                    else:
                        delta = predict_displacement(arm, x, params, target)
                        mse = (target - delta).square().mean().item()
                        h = (row["h4"].float() + delta).to(embeds.dtype)[None]
                        for depth in range(13, 17):
                            h = step(model, h, embeds, freqs, depth)
                    output = model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
                write(kind="article", i=i, arm=arm, mse=mse, displacement_energy=displacement_energy,
                      **metrics(output, teacher, row["ids"][1:]))
        write(kind="complete", seconds=time.perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "scratch", "panel", "params", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--load", action="store_true")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
