"""Disentangle deep prompt KV and a request-specific predictor of skipped depth."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step
from initial_state import apply_ridge, ridge


def pair(row, mode):
    if mode == "early":
        return row["e"].float(), row["h8"].float()
    return torch.cat((row["e"].float(), row["h4"].float()), -1), row["h12"].float()-row["h4"].float()


def local_delta(x, px, residual):
    # Each key has unit norm; the fixed ridge has the units of this Gram diagonal.
    cx = px - px.mean(0)
    gram = cx @ cx.T
    gram.diagonal().add_(.1)
    coeff = torch.linalg.solve(gram, residual-residual.mean(0))
    return ((x-px.mean(0)) @ cx.T) @ coeff + residual.mean(0)


def guesses(row, donor, p, mode, fit):
    x, y = pair(row, mode)
    all_x = F.normalize((x-fit["mx"])/fit["scale"], dim=-1)
    base = apply_ridge(x, fit)
    errors = y[:p] - base[:p]
    xq = all_x[p:]
    dx, dy = pair(donor, mode)
    dz = F.normalize((dx[:p]-fit["mx"])/fit["scale"], dim=-1)
    other = dy[:p] - apply_ridge(dx[:p], fit)
    lex = torch.zeros_like(base[p:])
    ids = row["ids"][:-1]
    for j, word in enumerate(ids[p:]):
        mask = (ids[:p] == word)
        if mask.any():
            lex[j] = errors[mask].mean(0)
    # Diagnostic only: project the true future residual onto the actual prefix row span.
    center = errors.mean(0)
    directions = errors - center
    gram = directions @ directions.T
    projected = (((y[p:]-base[p:]-center) @ directions.T) @ torch.linalg.pinv(gram, hermitian=True)) @ directions
    return dict(skip=None, global_fit=base[p:], prefix_mean=base[p:]+center,
                prompt=base[p:]+local_delta(xq, all_x[:p], errors),
                unrelated=base[p:]+local_delta(xq, dz, other), lexical=base[p:]+lex,
                span_oracle=base[p:]+projected+center)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    train = [v["i"] for v in panel if v.get("partition") == "calibration"]
    test = [v["i"] for v in panel if v.get("partition") == "evaluation"]
    calibration = {i:read_row(args.scratch,i) for i in train}
    model, _ = load_model(args.assets / "huginn", args.device)
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    p = args.prefix
    if not 0 < p < len(pos):
        raise ValueError("prefix must leave prediction positions")
    with args.output.open("x", buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r, allow_nan=False) + "\n")
        write(kind="setup", prefix=p, suffix=len(pos)-p, ridge=.1)
        for mode in ("early","middle"):
            xx, yy = zip(*(pair(row,mode) for row in calibration.values()))
            fit = ridge(torch.cat(xx), torch.cat(yy), 64)
            del xx, yy
            for j,i in enumerate(test):
                row = read_row(args.scratch, i)
                e = row["e"][None].to(args.device)
                teacher = model.predict_from_latents(row["h16"][None].to(args.device),position_ids=pos).logits.log_softmax(-1)
                start = initial(model,e,panel[0]["seed"]+i)[0].cpu() if mode=="early" else row["h4"]
                for arm, val in guesses(row,calibration[train[j % len(train)]],p,mode,fit).items():
                    state = (row["h8"] if mode=="early" else row["h12"]).clone()
                    if val is None:
                        state[p:] = start[p:]
                    else:
                        state[p:] = (val if mode=="early" else row["h4"][p:].float()+val).to(state)
                    h = state[None].to(e)
                    for t in range(9 if mode=="early" else 13,17):
                        h = step(model,h,e,freq,t)
                    pred = model.predict_from_latents(h,position_ids=pos).logits.log_softmax(-1)
                    write(kind="article",i=i,arm=mode+"_"+arm,
                          **metrics(pred[:,p:],teacher[:,p:],row["ids"][p+1:].to(args.device)))
            print(f"evaluated {mode}",flush=True)
        write(kind="complete")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--prefix",type=int,default=64)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
