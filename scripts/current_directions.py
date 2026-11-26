"""Buy a rank-64 observation of the current FFN input before choosing exact sparse rows."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from cached_neuron_age import Refresh, run
from candidate_margins import fingerprint
from candidate_margins_report import read
from causal_control import TRAIN_HASH
from ffn_jump import ANCHORS
from huginn_runtime import article_panel, initial, step
from observable_neurons import sensitivity, square_norm


RANK = 64


def calibrate(args, model, tok, layers):
    if fingerprint(args.train) != TRAIN_HASH:
        raise ValueError("wrong training split")
    held = {r["meta"]["article"] for r in read(args.control)
            if r["kind"] == "document" and r["corpus"] == "wiki_test"}
    docs = article_panel(args.train, tok, 96, 16, 121021, held)
    examples = [[] for _ in layers]
    means = [[] for _ in layers]
    pos = torch.arange(96, device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    for i, (_, cpu) in enumerate(docs):
        e, _ = model.embed_inputs(cpu[None, :-1].to(args.device), position_ids=pos)
        h = initial(model, e, 121050+i)
        for t in range(1,17):
            observed = []
            def capture(module, inputs):
                observed.append(inputs[0])
            with ExitStack() as stack:
                for l in layers:
                    stack.enter_context(l.fc.register_forward_pre_hook(capture))
                h = step(model, h, e, freq, t)
            if t in ANCHORS:
                history = [observed]
                continue
            previous = history[(i+t) % len(history)]
            for l, (now, old) in enumerate(zip(observed, previous, strict=True)):
                where = (i+t) % 6
                examples[l].append((now[0, where::6].float()-old[0, where::6].float()).to(now.dtype))
                means[l].append(now[0, where::6].float().mean(0))
            history.append(observed)
    banks, fractions = [], []
    for l, sample in enumerate(examples):
        data = torch.cat(sample).float().cpu()
        if data.shape != (2560, 5280):
            raise ValueError("training sample size differs")
        torch.manual_seed(121100+l)
        _, _, v = torch.pca_lowrank(data, q=80, center=False, niter=2)
        basis = v[:, :RANK].contiguous().to(torch.bfloat16)
        mean = torch.stack(means[l]).mean(0).to(torch.bfloat16).cpu()
        fractions.append(((data @ basis.float()).square().sum() / data.square().sum()).item())
        banks.append(dict(basis=basis, mean=mean))
    args.bases.parent.mkdir(exist_ok=True, parents=True)
    with args.bases.open("xb") as f:
        torch.save(banks, f)
    return banks, fractions, [meta for meta, _ in docs]


class Sketch(Refresh):
    def __init__(self, layers, moments, down, mode, banks):
        super().__init__(layers, moments, down, mode)
        self.banks = banks
        self.preview = {}
        self.projection_energy = []

    def select(self, i, x, gate, up, activation, stamp, history):
        basis, mean, product, offset, residual_gram = self.banks[i]
        def project(value):
            z = (value-mean) @ basis
            g, u = F.linear(z, product).chunk(2, -1)
            return z, g, u
        z, pred_g, pred_u = project(x)
        if self.mode == "sketch_absolute":
            bg, bu = offset.chunk(2)
            mu = F.silu(pred_g.float()+bg) * (pred_u.float()+bu) - activation.float()
            score = mu.square()
        else:
            if len(history) == 1:
                z0, g0, u0 = project(history[0])
                self.preview[i] = (g0.contiguous(), u0.contiguous(), [z0])
            last_g, last_u, old_z = self.preview[i]
            if len(old_z) != len(history):
                raise ValueError("projection stamp misaligned")
            g = gate.float() + (pred_g.float()-last_g.float())
            u = up.float() + (pred_u.float()-last_u.float())
            avg = F.silu(g)*u - (F.silu(gate.float())*up.float())
            dist = torch.stack([(x.float()-v.float()).square().sum(-1) for v in history], -1).gather(-1, stamp)
            proj = torch.stack([(z.float()-v.float()).square().sum(-1) for v in old_z], -1).gather(-1, stamp)
            variance = (dist-proj).clamp_min(0.) / (x.shape[-1]-RANK)
            score = avg.square()+variance*square_norm(*sensitivity(g, u), residual_gram).clamp_min(0.)
            self.projection_energy.append(torch.stack((proj.sum(), dist.sum())))
        ids = (score*self.down[i]).topk(self.keep, sorted=False).indices
        if self.mode == "sketch_delta":
            last_g.scatter_(-1, ids, pred_g.gather(-1, ids))
            last_u.scatter_(-1, ids, pred_u.gather(-1, ids))
            old_z.append(z)
        return ids


def prepare(args, model, tok, layers, grams, down):
    start = perf_counter()
    small, explained, docs = calibrate(args, model, tok, layers)
    banks = []
    for layer, saved, gram in zip(layers, small, grams, strict=True):
        basis, mean = (saved[k].to(args.device) for k in ("basis", "mean"))
        product = (layer.fc.weight.float() @ basis.float()).to(basis.dtype)
        g, u = product.float().chunk(2, 0)
        used = torch.stack((g.square().sum(-1), (g*u).sum(-1), u.square().sum(-1)), -1)
        offset = F.linear(mean, layer.fc.weight).float()
        banks.append((basis, mean, product, offset, gram-used))
    def make_runner(mode):
        if mode in ("sketch_absolute", "sketch_delta"):
            return Sketch(layers, grams, down, mode, banks)
        runner = Refresh(layers, grams, down, "distance" if mode == "wide_distance" else mode)
        if mode == "wide_distance":
            runner.keep += 928
        return runner
    modes = ("distance", "wide_distance", "sketch_absolute", "sketch_delta", "true_delta")
    meta = dict(rank=RANK, training_sha256=TRAIN_HASH, training_docs=docs, training_energy_fractions=explained,
                bases_sha256=fingerprint(args.bases), control_sha256=fingerprint(args.control),
                widths={"wide_distance":5408}, preparation_seconds=perf_counter()-start)
    print("calibration ready", round(meta["preparation_seconds"],1), flush=True)
    return modes, make_runner, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "texts", "books", "previous", "control", "train", "bases", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="musa")
    run(p.parse_args(), prepare)
