"""Measure privileged low-rank controls between two real Ouro passes on self-written long histories."""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import pass_once
from huginn_runtime import sync
from layer_history import REV, digest
from natural_lookup import QueryBank
from ouro_frontier import load_ouro
from packed_decisions import Layout, PackedRead, questions
from paired_retrieval import CAPACITY, PREFIX
from prefill_dependencies import source_ids
from prompt_kv import last_prompt
from real_row_refresh import native_build


RANK, SAMPLES, STEPS = 32, 2048, 12
PICKS = (("0-1-0", "0-0-0"), ("1-0-0", "1-0-1"))
DEPTHS = {"12": (0, 1), "14": (0, 3), "134": (0, 2, 3), "full": (0, 1, 2, 3)}


def replace_self(history, current, at):
    return torch.cat((history[:, :, :at], current, history[:, :, at+1:]), dim=2)


def check_gradient():
    gen = torch.Generator().manual_seed(94001)
    q, k, v = [torch.randn(1, 3, n, 6, generator=gen, dtype=torch.float64) for n in (1, 11, 11)]
    kk, vv = [torch.randn(q.shape, generator=gen, dtype=q.dtype).requires_grad_() for _ in range(2)]
    ix = torch.tensor([[1,2,10,3,4], [0,1,10,5,8], [7,3,10,1,2]])
    head = torch.arange(3)[:, None]
    def apply(a, b):
        out = (q @ a.transpose(-1, -2)).softmax(-1) @ b
        return (out, *torch.autograd.grad(out.square().sum(), (kk, vv)))
    native = apply(replace_self(k, kk, 10)[0, head, ix][None], replace_self(v, vv, 10)[0, head, ix][None])
    fixed = apply(replace_self(k[0, head, ix][None], kk, 2), replace_self(v[0, head, ix][None], vv, 2))
    error = max(float((a-b).detach().abs().max()) for a, b in zip(native, fixed, strict=True))
    if error > 1e-10:
        raise ValueError("detached history changed a current KV gradient or read")
    return error


class Directions:
    def __init__(self, shallow, third, positions):
        self.positions = positions.cpu()
        self.keys = F.normalize(shallow.float(), dim=-1)
        self.delta = third.float() - shallow.float()
        self.scale = float(self.delta.norm(dim=-1).median()) / sqrt(RANK)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(94001)
            _, _, basis = torch.pca_lowrank(self.delta, q=RANK+8, center=False, niter=4)
        self.fixed = basis[:, :RANK].T.contiguous()
        self.covered = float((self.delta @ self.fixed.T).square().sum() / self.delta.square().sum())

    def for_word(self, h, mode):
        scores = self.keys @ F.normalize(h.float().flatten().cpu(), dim=0)
        ids = scores.topk(RANK).indices
        directions = self.fixed
        if mode == "local":
            _, singular, v = torch.linalg.svd(self.delta[ids], full_matrices=False)
            directions = v[singular > 1e-6 * singular[0]]
        return (directions.to(h.device), self.delta[ids[0]].to(h.device),
                self.positions[ids].tolist(), float(scores[ids[0]]))


class FixedRead:
    """Gather immutable history once. Each trial recomputes the current key and value at every layer."""
    def __init__(self, bank, reader):
        self.index = len(reader.near)-1
        self.pairs = []
        for layer in range(24):
            ids = reader.selected[layer]
            if not bool((ids[:, self.index] == bank.pos).all()) or bool((ids > bank.pos).any()):
                raise ValueError("incorrect causal or current address")
            self.pairs.append(tuple(t[0, reader.heads, ids][None] for t in bank.buffers[72+layer]))

    def __call__(self, module, q, k, v, mask, scaling, **kwargs):
        if mask is not None or k.shape[2] != 1:
            raise ValueError("expected only the current key/value in a fixed-history trial")
        key, value = self.pairs[module.layer_idx]
        key = replace_self(key, k, self.index)
        value = replace_self(value, v, self.index)
        prob = ((q @ key.transpose(-1, -2)) * scaling).float().softmax(-1).to(v.dtype)
        return (prob @ value).transpose(1,2).contiguous(), None


def divergence(lp, target):
    return (target.exp() * (target-lp)).sum()


def metrics(lp, target, label, foil):
    top = int(lp.argmax())
    return dict(kl=float(divergence(lp, target)), top=top, teacher_top=int(target.argmax()),
                nll=-float(lp[label]), margin=float(lp[label]-lp[foil]) if foil is not None else None)


class Material:
    def __init__(self, model, source, ids, device):
        self.model, self.source, self.device = model, source, device
        positions = torch.linspace(0, PREFIX-2, SAMPLES).round().long().to(device)
        states = []
        def capture(module, inputs, out):
            states.append(out[0].index_select(0, positions).detach().cpu() if len(states) in (0, 2) else None)
        hook = model.model.norm.register_forward_hook(capture)
        start = perf_counter()
        try:
            self.bank, _ = native_build(model, source, ids, CAPACITY, "native")
        finally:
            hook.remove()
        last_prompt(model, source, self.bank, ids)
        self.means = BlockMeans(SimpleNamespace(prefix=PREFIX, buffers=self.bank.buffers[:24]), keys_only=True)
        sync(device)
        self.preparation_seconds = perf_counter()-start
        if len(states) != 4 or len(positions.unique()) != SAMPLES:
            raise ValueError("incomplete paid prompt boundary sample")
        start = perf_counter()
        self.directions = Directions(states[0], states[2], positions)
        self.fit_seconds = perf_counter()-start
        self.at = torch.arange(CAPACITY, device=device)

    def reader(self, full=False):
        return PaddedFull() if full else SharedReader("shared4096", self.means, None, CAPACITY,
                                                    self.model.config.num_attention_heads, self.device)

    def head(self, h):
        return self.model.lm_head(h[:, -1:])[0, 0].float().log_softmax(-1)

    def packed(self, tokens, depths):
        layout = Layout(PREFIX, len(tokens), self.device)
        h = self.model.model.embed_tokens(torch.tensor(tokens, device=self.device)[None])
        rotary = self.model.model.rotary_emb(h, layout.pos[None])
        bank = QueryBank(self.bank, len(tokens))
        reader = PackedRead(layout, self.means, "eager" if depths == DEPTHS["full"] else "wide")
        out = []
        with patch.object(self.source, "eager_attention_forward", reader):
            for d in depths:
                h = pass_once(self.model, h, bank, layout.pos, rotary, d)
                out.append(h[:, -1:])
        if reader.count != 24*len(depths):
            raise ValueError("incomplete packed history")
        return out

    def first(self, j, token, reader):
        pos = PREFIX+j
        self.bank.pos = pos
        at = self.at[pos:pos+1]
        reader.begin(pos)
        h = self.model.model.embed_tokens(torch.tensor([[token]], device=self.device))
        rot = self.model.model.rotary_emb(h, at[None])
        with patch.object(self.source, "eager_attention_forward", reader):
            h = pass_once(self.model, h, self.bank, at, rot, 0)
        return h, at, rot

    def finish(self, h, at, rot, reader, depths):
        states = []
        with patch.object(self.source, "eager_attention_forward", reader):
            for d in depths:
                h = pass_once(self.model, h, self.bank, at, rot, d)
                states.append(h)
        return states


def fit_word(mat, h, at, rot, reader, ref, h3, mode, label, foil):
    fixed = FixedRead(mat.bank, reader)
    basis, near, donors, similarity = mat.directions.for_word(h, mode)
    scale = mat.directions.scale
    def late(state):
        return mat.head(pass_once(mat.model, state, None, at, rot, 3))
    def corrected(a):
        return (h.float() + scale*(a @ basis)).to(h.dtype)
    actual = (h3-h.float()).flatten()
    proj = (actual @ basis.T) / scale
    zero = torch.zeros_like(proj)
    with patch.object(mat.source, "eager_attention_forward", fixed):
        alternatives = {name: metrics(late(state), ref, label, foil) for name, state in
                        (("zero", h), ("nearest", (h.float()+near).to(h.dtype)),
                         ("projection", corrected(proj)), ("true_h3", h3.to(h.dtype)))}
        best = zero if alternatives["zero"]["kl"] < alternatives["projection"]["kl"] else proj
        a = best.clone().requires_grad_()
        optim = torch.optim.Adam([a], lr=.10, foreach=False)
        best_kl = float("inf")
        best_top = None
        trace = []
        with torch.enable_grad():
            for i in range(STEPS+1):
                lp = late(corrected(a))
                loss = divergence(lp, ref)
                val = float(loss.detach())
                if val < best_kl:
                    best_kl, best = val, a.detach().clone()
                    best_top = int(lp.detach().argmax())
                trace.append(val)
                if i == STEPS:
                    break
                optim.zero_grad(set_to_none=True)
                loss.backward()
                if i == 8:
                    optim.param_groups[0]["lr"] = .05
                optim.step()
    del fixed, loss, lp
    reader.count = 24
    result = mat.head(mat.finish(corrected(best), at, rot, reader, (3,))[-1])
    actual = metrics(result, ref, label, foil)
    if abs(actual["kl"]-best_kl) > .001 or actual["top"] != best_top or reader.count != 48:
        raise ValueError(f"regular cache and differentiable cache differ: {actual['kl']}, {best_kl}")
    return dict(**actual, controls=alternatives, trace=trace, donor_positions=donors,
                cosine=similarity, rank=len(best), coefficients=best.cpu().tolist(), fixed_top=best_top)


def evaluate(mat, tokens, labels, foil, question, emit):
    natural = question is None
    if natural:
        targets, h3s = [], []
        reader = mat.reader(True)
        for j, token in enumerate(tokens):
            h, at, rot = mat.first(j, token, reader)
            states = mat.finish(h, at, rot, reader, (1, 2, 3))
            targets.append(mat.head(states[-1]))
            h3s.append(states[1].float())
        indices = list(range(len(tokens)))
    else:
        states = mat.packed(tokens, DEPTHS["full"])
        targets, h3s = [mat.head(states[-1])], [states[2].float()]
        indices = [len(tokens)-1]
        full = metrics(targets[0], targets[0], labels[0], foil)
        if full["top"] != question["top"] or abs(full["margin"]-question["margin"]) > 1e-4:
            raise ValueError("four-loop packed teacher has changed")
    for mode in ("12", "14", "134", "fixed", "local"):
        reader = mat.reader()
        depths = DEPTHS.get(mode, DEPTHS["14"])
        if not natural:
            mat.packed(tokens[:-1], depths)
        for j, label, ref, h3 in zip(indices, labels, targets, h3s, strict=True):
            h, at, rot = mat.first(j, tokens[j], reader)
            if mode in DEPTHS:
                lp = mat.head(mat.finish(h, at, rot, reader, depths[1:])[-1])
                result = metrics(lp, ref, label, foil)
            else:
                result = fit_word(mat, h, at, rot, reader, ref, h3, mode, label, foil)
            emit(mode=mode, j=j, label=label, foil=foil, teacher_nll=-float(ref[label]),
                 teacher_margin=float(ref[label]-ref[foil]) if foil is not None else None, **result)


def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    check = check_gradient()
    if args.check:
        print("CPU forward and gradient error", check)
        return
    model, tok, source = load_ouro(args.ouro, args.device)
    model.requires_grad_(False)
    spec, contexts = questions(args, tok)
    if json.loads(args.questions.read_text()) != json.loads(json.dumps(spec)) or spec["revision"] != REV:
        raise ValueError("different prompt, questions or model")
    answers = {(r["i"], r["swap"], r["query"]): r["arms"]["full"] for r in read(args.answers) if r["kind"]=="answer"}
    with args.output.open("x", buffering=1) as file, torch.no_grad():
        def write(**row):
            file.write(json.dumps(row, allow_nan=False)+"\n")
        write(kind="setup", revision=REV, prefix=PREFIX, torch=str(torch.__version__), device=torch.musa.get_device_name(),
              questions_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest(),
              rank=RANK, positions=SAMPLES, steps=STEPS, natural=10, picks=PICKS, cpu_error=check)
        for i, (name, offset, cpu) in enumerate(source_ids(args, tok)):
            tick = perf_counter()
            book = spec["books"][i]
            if (name, offset, digest(cpu)) != (book["name"], book["char_offset"], book["token_sha256"]):
                raise ValueError("incorrect natural source")
            write(kind="document", i=i, name=name, token_sha256=digest(cpu))
            for swap, context in enumerate(contexts[i]):
                mat = Material(model, source, context.to(args.device), args.device)
                write(kind="material", i=i, swap=swap, hash=digest(context), fit_s=mat.fit_seconds,
                      prep_s=mat.preparation_seconds, pca_energy=mat.directions.covered, coordinate_scale=mat.directions.scale)
                def run(label, tokens, gold, foil=None, qa=None):
                    evaluate(mat, tokens, gold, foil, qa,
                             lambda **v: write(kind="word", i=i, swap=swap, sample=label, **v))
                    print(name, swap, label, round(perf_counter()-tick, 2), flush=True)
                if not swap:
                    run("natural", cpu[PREFIX:PREFIX+10].tolist(), cpu[PREFIX+1:PREFIX+11].tolist())
                for qid in PICKS[i]:
                    q = next(q for q in book["questions"] if q["id"] == qid)
                    gold, foil = (q["foil"], q["gold"]) if swap else (q["gold"], q["foil"])
                    run(qid, q["tail_ids"], [gold], foil, answers[i,swap,qid])
                del mat
                torch.musa.empty_cache()
            elapsed = perf_counter()-tick
            write(kind="document_complete", i=i, seconds=elapsed)
            if not i and elapsed > 115:
                break
        write(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","questions","answers"):
        p.add_argument(name, type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    p.add_argument("--device", default="musa")
    main(p.parse_args())
