"""Test static lexical orbits and context-conditioned entry states for frozen Huginn."""

import argparse
import json
from pathlib import Path
import time

import torch

from evaluate import metrics, read_row
from huginn_runtime import load_model, step


class Past:
    def __init__(self, snapshot=None):
        self.history = {} if snapshot is None else snapshot
        self.record = snapshot is None

    def update(self, k, v, index):
        i = int(index)
        if self.record:
            self.history[i] = k.contiguous(), v.contiguous()
            return k, v
        old_k, old_v = self.history[i]
        def join(old, new):
            return torch.cat((old.expand(new.shape[0], -1, -1, -1), new), dim=2).contiguous()
        return join(old_k, k), join(old_v, v)


def initial_orbit(model, ids, pos, cache):
    e, _ = model.embed_inputs(ids, cache_position=pos, past_key_values=cache)
    freq = model.freqs_cis.index_select(1, pos)
    h = torch.zeros_like(e)
    for t in range(1, 9):
        h = step(model, h, e, freq, t, cache)
    return e, h


def make_table(model, words, prefix, device):
    cache = None
    if prefix is not None:
        snapshot = Past()
        positions = torch.arange(len(prefix), device=device)
        initial_orbit(model, prefix[None].to(device), positions, snapshot)
        cache = Past(snapshot.history)
    pos = torch.tensor([0 if prefix is None else len(prefix)], device=device)
    est, states = [], []
    for chunk in words.split(64):
        e, h = initial_orbit(model, chunk[:, None].to(device), pos, cache)
        est.append(e[:, 0].cpu())
        states.append(h[:, 0].cpu())
    return torch.cat(est), torch.cat(states)


def ridge(x, y, rank):
    mx, my = x.mean(0), y.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(.03)
    z, t = (x-mx)/scale, y-my
    torch.manual_seed(1608)
    _, _, v = torch.pca_lowrank(t, q=rank+16, center=False, niter=3)
    q = v[:, :rank].contiguous()
    gram = z@z.T
    lam = .05 * gram.diagonal().mean()
    gram.diagonal().add_(lam)
    coef = z.T @ torch.linalg.solve(gram, t@q)
    return dict(mx=mx, my=my, scale=scale, coef=coef, q=q)


def apply_ridge(x, r):
    return ((x-r["mx"])/r["scale"] @ r["coef"]) @ r["q"].T + r["my"]


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    train = [v["i"] for v in panel if v.get("partition") == "calibration"]
    test = [v["i"] for v in panel if v.get("partition") == "evaluation"]
    rows = {i: {k:v for k,v in read_row(args.scratch,i).items() if k in ("ids","e","h8","h16")}
            for i in train+test}
    words = torch.cat([r["ids"][:-1] for r in rows.values()]).unique(sorted=True)
    def indices(r):
        return torch.searchsorted(words, r["ids"][:-1])
    prefix = rows[train[0]]["ids"][:24]
    _, iso = make_table(model, words, None, args.device)
    e_ref, h_ref = make_table(model, words, prefix, args.device)
    train_e = torch.cat([rows[i]["e"].float() for i in train])
    train_h = torch.cat([rows[i]["h8"].float() for i in train])
    train_key = torch.cat([indices(rows[i]) for i in train])
    direct = ridge(train_e, train_h, 64)
    adjust = ridge(train_e-e_ref[train_key].float(), train_h-h_ref[train_key].float(), 64)
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    with args.output.open("x", buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r, allow_nan=False) + "\n")
        write(kind="setup", words=len(words), reference_prefix=prefix.tolist(), table_bytes=iso.numel()*2,
              dense_single_table_bytes=model.config.vocab_size*model.config.n_embd*2)
        started = time.perf_counter()
        for i in test:
            row = rows[i]
            e = row["e"][None].to(args.device)
            key = indices(row)
            teacher = model.predict_from_latents(row["h16"][None].to(args.device), position_ids=pos).logits.log_softmax(-1)
            possibilities = {"skip":None, "zero":torch.zeros_like(row["e"]),
                "mean":direct["my"].expand_as(row["e"]), "isolated":iso[key],
                "reference":h_ref[key], "direct":apply_ridge(row["e"].float(),direct),
                "reference_adjust":h_ref[key].float()+apply_ridge(row["e"].float()-e_ref[key].float(),adjust),
                "oracle":row["h8"]}
            for arm, start in possibilities.items():
                if start is None:
                    h = row["h8"][None].to(args.device)
                else:
                    h = start[None].to(e)
                    for t in range(9, 17):
                        h = step(model, h, e, freq, t)
                if arm == "oracle" and not torch.equal(h[0].cpu(), row["h16"]):
                    raise ValueError("true entry state did not reproduce the teacher")
                pred = model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
                write(kind="article", arm=arm, i=i, **metrics(pred,teacher,row["ids"][1:].to(args.device)))
        write(kind="complete", seconds=time.perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
