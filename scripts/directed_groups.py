"""Screen equal-width FFN refreshes using depth history or a future pairwise margin."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from candidate_margins import FourBit, documents, fingerprint, passes, readout, shortlist
from candidate_margins_report import read
from causal_control import REV
from evaluate import metrics
from huginn_runtime import initial, load_model, step, sync


SDPA = F.scaled_dot_product_attention
WIDTH = 32
MODES = ("fixed", "old_level", "old_delta", "current_delta", "pair_group", "pair_neuron")


def local_attention(q, k, v, *, is_causal, dropout_p):
    """Native output with the query token's own Q/K/V Jacobian, holding past rows fixed."""
    if not is_causal or dropout_p or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("expected full causal self-attention with equal head counts")
    with torch.no_grad():
        native = SDPA(q, k, v, is_causal=True, dropout_p=0.)
    scale = 1 / sqrt(q.shape[-1])
    mask = torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool, device=q.device).tril()
    logits = (q.float() @ k.detach().float().transpose(-1, -2)) * scale
    p = logits.masked_fill(~mask, float("-inf")).softmax(-1)
    averaged = p @ v.detach().float()
    p_self = p.detach().diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    key_change = ((k - k.detach()).float() * q.detach().float()).sum(-1, keepdim=True) * scale
    surrogate = averaged + p_self * ((v - v.detach()).float() + key_change * (v.detach().float() - averaged.detach()))
    return native + (surrogate - surrogate.detach()).to(native.dtype)


def mask_for(scores, group, signed=False):
    grouped = scores.unflatten(-1, (-1, group)).sum(-1)
    if signed:
        grouped = grouped.abs()
    n = grouped.shape[-1]
    if n % 4 or n < 4:
        raise ValueError("invalid quarter-width budget")
    ids = grouped.topk(n // 4, sorted=False).indices
    return torch.zeros_like(grouped, dtype=torch.bool).scatter_(-1, ids, True)


def check():
    # Compare the joint VJP with the diagonal token blocks of native autograd.
    torch.manual_seed(118)
    q, k, v = (torch.randn(1, 2, 6, 4).requires_grad_() for _ in range(3))
    g = torch.randn_like(q)
    actual = local_attention(q, k, v, is_causal=True, dropout_p=0.)
    reference = SDPA(q, k, v, is_causal=True, dropout_p=0.)
    if not torch.equal(actual, reference):
        raise ValueError("attention forward changed")
    local = torch.autograd.grad((actual * g).sum(), (q, k, v))
    maximum = 0.
    for t in range(q.shape[2]):
        single = torch.autograd.grad((reference[:, :, t] * g[:, :, t]).sum(), (q, k, v), retain_graph=True)
        for joint, separate in zip(local, single):
            error = (joint[:, :, t] - separate[:, :, t]).abs().max().item()
            maximum = max(maximum, error)
    scores = torch.tensor([[[5., -5., 1., 1., -3., -3., 0., 0.]]])
    if maximum > 3e-6 or mask_for(scores, 2, signed=True).flatten().tolist() != [False, False, True, False]:
        raise ValueError("self derivative or signed grouping is incorrect")
    return maximum


def capture(stack, layers):
    bank = []
    def save(module, args):
        bank.append(args[0])
    for layer in layers:
        stack.enter_context(layer.proj.register_forward_pre_hook(save))
    return bank


def ordered_ids(logits, candidates):
    ids = candidates.sort(-1).values
    order = logits.gather(-1, ids).argsort(dim=-1, descending=True, stable=True)
    return ids.gather(-1, order)


def reference_scores(model, layers, h4, embeds, freq, candidates, a4):
    with torch.enable_grad(), ExitStack() as stack:
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", local_attention))
        activations = capture(stack, layers)
        h = step(model, h4.detach().requires_grad_(), embeds, freq, 5)
        logits = readout(model, h, freq)[1]
        if len(activations) != len(layers):
            raise ValueError("incomplete FFN trace")
        pair = ordered_ids(logits.detach(), candidates)[:, :2]
        winners = logits.gather(1, pair)
        gradients = torch.autograd.grad((winners[:, 0] - winners[:, 1]).sum(), activations)
        signed = [g.detach().float() * (a.detach().float() - old.float())
                  for g, a, old in zip(gradients, activations, a4, strict=True)]
    return logits.detach(), [a.detach() for a in activations], signed


def energy(new, old, norm):
    return (new.float() - old.float()).square() * norm


def coverage(mask, signed, group):
    scores = signed.unflatten(-1, (-1, group)).sum(-1).abs()
    return torch.stack(((scores * mask).sum(), scores.sum()))


def mixed_projection(mask, group, current, old):
    return torch.where(mask.unsqueeze(-1), current.unflatten(-1, (-1, group)),
                       old.unflatten(-1, (-1, group))).flatten(-2)


def execute(model, layers, mode, h4, e, freq, a3, a4, a5, signed, norms):
    fractions = []
    def replace(i, module, args):
        current = args[0]
        group = 1 if mode == "pair_neuron" else WIDTH
        if mode == "fixed":
            indices = torch.arange(current.shape[-1] // group, device=current.device)
            mask = (indices % 4 == 0).expand(*current.shape[:-1], -1)
        elif mode == "old_level":
            mask = mask_for(a4[i].float().square() * norms[i], group)
        elif mode == "old_delta":
            mask = mask_for(energy(a4[i], a3[i], norms[i]), group)
        elif mode == "current_delta":
            mask = mask_for(energy(current, a4[i], norms[i]), group)
        else:
            mask = mask_for(signed[i], group, signed=True)
        # Compare every selector on the same full-path Jacobian and activations.
        native_mask = mask_for(energy(a5[i], a4[i], norms[i]), group) if mode == "current_delta" else mask
        fractions.append(coverage(native_mask, signed[i], group))
        return (mixed_projection(mask, group, current, a4[i]),)
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.enter_context(layer.proj.register_forward_pre_hook(partial(replace, i)))
        h = step(model, h4, e, freq, 5)
    if len(fractions) != 4:
        raise ValueError("incomplete partial FFN execution")
    return readout(model, h, freq)[1], torch.stack(fractions).cpu().tolist()


@torch.no_grad()
def run(args):
    start = perf_counter()
    torch.set_num_threads(8)
    ref, crossed = read(args.reference), read(args.crossed)
    source = ref[0]
    if (source["revision"] != REV or fingerprint(args.books) != source["pg19_panel_sha256"]
            or fingerprint(args.assets / "test.parquet") != source["wiki_test_sha256"]
            or crossed[0]["reference_sha256"] != fingerprint(args.reference)
            or any(log[-1]["kind"] != "complete" for log in (ref, crossed))):
        raise ValueError("different reference panel")
    docs = {(r["corpus"], r["i"]): r for r in ref if r["kind"] == "document"}
    controls = {(r["corpus"], r["i"], r["arm"]): r for r in crossed if r["kind"] == "arm"}
    model, tok = load_model(args.assets / "huginn", args.device)
    model.requires_grad_(False)
    layers = [block.mlp for block in model.transformer.core_block]
    quant = FourBit(model)
    with quant.apply():
        norms = [layer.proj.weight.float().square().sum(0) for layer in layers]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", buffering=1) as f:
        def emit(**r):
            f.write(json.dumps(r, allow_nan=False) + "\n")
        emit(kind="setup", reference=source, inputs={p.name: fingerprint(p) for p in (args.reference, args.crossed)},
             torch=str(torch.__version__), device=torch.musa.get_device_name(), group=WIDTH, fraction=.25,
             modes=MODES, derivative="full fifth Q4 top-eight winner vs runner-up, fixed historical K/V")
        for corpus, i, meta, cpu in documents(args, tok):
            key = (corpus, i)
            doc = docs[key]
            if meta != doc["meta"] or cpu[1:].tolist() != doc["labels"]:
                raise ValueError("different evaluation window")
            ids = cpu.to(args.device)
            pos = torch.arange(len(cpu) - 1, device=args.device)
            e, _ = model.embed_inputs(ids[None, :-1], position_ids=pos)
            h0 = initial(model, e, doc["seed"])
            freq = model.freqs_cis.index_select(1, pos)
            teacher = passes(model, e, h0, freq, (8,))[8][1].log_softmax(-1)
            emit(kind="document", corpus=corpus, i=i, seed=doc["seed"], token_sha256=doc["token_sha256"])
            with quant.apply():
                h = step(model, h0, e, freq, 1)
                h = step(model, h, e, freq, 2)
                with ExitStack() as stack:
                    a3 = capture(stack, layers)
                    h = step(model, h, e, freq, 3)
                with ExitStack() as stack:
                    a4 = capture(stack, layers)
                    h4 = step(model, h, e, freq, 4)
                q4 = readout(model, h4, freq)[1]
                candidates = shortlist(q4)
                def record(arm, logits, control=None, fraction=None):
                    lp = logits.log_softmax(-1)
                    values = metrics(lp[None], teacher[None], ids[1:])
                    choices = logits.argmax(-1).tolist()
                    if control is not None:
                        old = controls[corpus, i, control]
                        if choices != old["chosen"] or any(abs(values[k] - old[k]) > 1e-5 for k in values):
                            raise ValueError(f"{corpus} {i} native {arm} differs")
                    emit(kind="arm", corpus=corpus, i=i, arm=arm, **values, chosen=choices,
                         shortlist_winner=ordered_ids(logits, candidates)[:, 0].tolist(), coverage=fraction)
                record("bf8", teacher, "bf8")
                record("q4", q4, "q4")
                q5, a5, signed = reference_scores(model, layers, h4, e, freq, candidates, a4)
                record("q5", q5, "current_current")
                with ExitStack() as stack:
                    for layer, old in zip(layers, a4, strict=True):
                        stack.enter_context(layer.proj.register_forward_pre_hook(lambda mod, args, value=old: (value,)))
                    replay = step(model, h4, e, freq, 5)
                record("replay", readout(model, replay, freq)[1], "current_replay")
                for mode in MODES:
                    logits, retained = execute(model, layers, mode, h4, e, freq, a3, a4, a5, signed, norms)
                    record(mode, logits, fraction=retained)
            if i == 0:
                print(corpus, "first document verified", round(perf_counter() - start, 1), flush=True)
        sync(args.device)
        emit(kind="complete", documents=len(docs), seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "books", "reference", "crossed", "output"):
        parser.add_argument(key, type=Path, nargs="?")
    parser.add_argument("--device", default="musa")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(json.dumps({"max_cpu_self_vjp_error": check()}))
    else:
        run(args)
