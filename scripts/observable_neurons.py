"""Choose recurrent FFN rows using their cached gates and paid current-input observations."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple
from unittest.mock import patch

import torch
from torch.nn import functional as F

from candidate_margins import FourBit, documents, fingerprint, passes, readout, shortlist
from candidate_margins_report import read
from causal_control import REV
from directed_groups import ordered_ids
from evaluate import metrics
from huginn_runtime import initial, load_model, step, sync


TILE, PROBES = 32, 4
MODES = ("old_level", "old_delta", "tangent_rms", "secant_rms", "tile_rms", "wider_rms", "current_delta")


class State(NamedTuple):
    x: torch.Tensor
    g: torch.Tensor
    u: torch.Tensor
    a: torch.Tensor


def capture(stack, layers):
    states = []
    def remember(module, args, value):
        g, u = value.chunk(2, -1)
        states.append(State(args[0], g, u, F.silu(g) * u))
    for layer in layers:
        stack.enter_context(layer.fc.register_forward_hook(remember))
    return states


def row_moments(fc, tile):
    gate, up = (w.float().unflatten(-1, (-1, tile)) for w in fc.chunk(2, 0))
    tiles = torch.stack((gate.square().sum(-1), (gate * up).sum(-1), up.square().sum(-1)), -1)
    return tiles.sum(1), tiles.transpose(0, 1).contiguous()


def sensitivity(g, u):
    p = torch.sigmoid(g)
    return u * p * (1 + g * (1 - p)), F.silu(g)


def square_norm(cg, cu, moments):
    gg, gu, uu = moments.unbind(-1)
    return cg.square() * gg + (2 * cg * cu) * gu + cu.square() * uu


def conditional_power(fc, states, x, moments, mode, tile=TILE, count=PROBES):
    third, fourth = states
    g, u = fourth.g.float(), fourth.u.float()
    full, tiled = moments
    if mode in ("tangent_rms", "wider_rms"):
        return square_norm(*sensitivity(g, u), full).clamp_min(0.)
    dx = x.float() - fourth.x.float()
    width = dx.shape[-1]
    if mode == "secant_rms":
        last = fourth.x.float() - third.x.float()
        length2 = last.square().sum(-1, keepdim=True)
        denom = length2.clamp_min(1e-20)
        alpha = (dx * last).sum(-1, keepdim=True) / denom
        dg, du = g - third.g.float(), u - third.u.float()
        g_hat, u_hat = g + alpha * dg, u + alpha * du
        cg, cu = sensitivity(g_hat, u_hat)
        variance = (dx - alpha * last).square().sum(-1, keepdim=True) / (width - (length2 > 0).float())
        residual_norm = square_norm(cg, cu, full) - (cg * dg + cu * du).square() / denom
    elif mode == "tile_rms":
        blocks = dx.unflatten(-1, (-1, tile))
        indices = blocks.square().sum(-1).topk(count, sorted=False).indices
        selected = torch.zeros_like(blocks[..., 0], dtype=torch.bool).scatter_(-1, indices, True)
        observed = (blocks * selected.unsqueeze(-1)).flatten(-2)
        # Zeroing the other columns simulates just these tiles on the original matrix.
        dg, du = F.linear(observed.to(fc.dtype), fc).float().chunk(2, -1)
        g_hat, u_hat = g + dg, u + du
        cg, cu = sensitivity(g_hat, u_hat)
        remainder = full - tiled[indices[..., 0]]
        for at in range(1, count):
            remainder = remainder - tiled[indices[..., at]]
        variance = (dx - observed).square().sum(-1, keepdim=True) / (width - count * tile)
        residual_norm = square_norm(cg, cu, remainder)
    else:
        raise ValueError(mode)
    mean_change = F.silu(g_hat) * u_hat - F.silu(g) * u
    return mean_change.square() + variance * residual_norm.clamp_min(0.)


def check():
    torch.manual_seed(119)
    m, d = 8, 12
    w = torch.randn(2*m, d)
    wg, wu = w.chunk(2, 0)
    def project(x):
        g, u = F.linear(x, w).chunk(2, -1)
        return State(x, g, u, F.silu(g) * u)
    a, b = (project(torch.randn(1, 2, d)) for _ in range(2))
    moments = row_moments(w, 3)
    cg, cu = sensitivity(b.g, b.u)
    actual = (cg.unsqueeze(-1) * wg + cu.unsqueeze(-1) * wu).square().sum(-1)
    tangent = conditional_power(w, (a, b), b.x, moments, "tangent_rms")
    secant_x = b.x + .5 * (b.x - a.x)
    delta = torch.zeros_like(b.x)
    delta[..., 3:6] = .5
    outputs = [(tangent, actual),
               (conditional_power(w, (a, b), secant_x, moments, "secant_rms"), (project(secant_x).a-b.a).square()),
               (conditional_power(w, (a, b), b.x+delta, moments, "tile_rms", 3, 1), (project(b.x+delta).a-b.a).square())]
    errors = [(v-t).abs().max().item() for v,t in outputs]
    if any(not torch.allclose(v, t, rtol=1e-4, atol=2e-5) for v, t in outputs):
        raise ValueError(f"row-moment or observed-coordinate identity failed: {errors}")
    return dict(zip(("tangent_max_abs", "secant_max_abs", "tile_max_abs"), errors))


def sparse_step(model, layers, moments, down, a3, a4, mode, h4, e, freq):
    retained = []
    def forward(i, x):
        layer, old = layers[i], a4[i]
        if mode == "old_level":
            power = old.a.float().square()
        elif mode == "old_delta":
            power = (old.a.float() - a3[i].a.float()).square()
        elif mode != "current_delta":
            power = conditional_power(layer.fc.weight, (a3[i], old), x, moments[i], mode)
        keep = 4928 if mode == "wider_rms" else old.a.shape[-1] // 4
        def select(value):
            return (value * down[i]).topk(keep, sorted=False).indices
        if mode != "current_delta":
            ids = select(power)
        g, u = layer.fc(x).chunk(2, -1)
        fresh = layer.nonlin(g) * u
        delta2 = (fresh.float() - old.a.float()).square()
        if mode == "current_delta":
            ids = select(delta2)
        en = delta2 * down[i]
        retained.append(torch.stack((en.gather(-1, ids).sum(), en.sum())))
        mixed = old.a.scatter(-1, ids, fresh.gather(-1, ids))
        return layer.proj(mixed)
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.enter_context(patch.object(layer, "forward", partial(forward, i)))
        h = step(model, h4, e, freq, 5)
    if len(retained) != 4:
        raise ValueError("incomplete FFN refresh")
    return readout(model, h, freq)[1], torch.stack(retained).cpu().tolist()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(8)
    start = perf_counter()
    ref, previous = read(args.reference), read(args.previous)
    source = ref[0]
    if (previous[-1]["kind"] != "complete" or previous[0]["inputs"][args.reference.name] != fingerprint(args.reference)
            or source["revision"] != REV or fingerprint(args.books) != source["pg19_panel_sha256"]
            or fingerprint(args.assets / "test.parquet") != source["wiki_test_sha256"]):
        raise ValueError("different model or panel")
    docs = {(r["corpus"], r["i"]): r for r in ref if r["kind"] == "document"}
    controls = {(r["corpus"], r["i"], r["arm"]): r for r in previous if r["kind"] == "arm"}
    model, tok = load_model(args.assets / "huginn", args.device)
    model.requires_grad_(False)
    layers = [b.mlp for b in model.transformer.core_block]
    quant = FourBit(model)
    with quant.apply():
        moments = [row_moments(l.fc.weight, TILE) for l in layers]
        down = [l.proj.weight.float().square().sum(0) for l in layers]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, allow_nan=False) + "\n")
        emit(kind="setup", reference=source, inputs={p.name: fingerprint(p) for p in (args.reference, args.previous)},
             torch=str(torch.__version__), device=torch.musa.get_device_name(), modes=MODES, fraction=.25,
             wider_rows=4928, input_tiles=4, tile_width=32, coverage_metric="own_weighted_energy_fraction",
             reused_control="E118 replay, same teacher, Q4, Q5 and text checked")
        for corpus, i, meta, cpu in documents(args, tok):
            doc = docs[corpus, i]
            if meta != doc["meta"] or cpu[1:].tolist() != doc["labels"]:
                raise ValueError("different input text")
            ids = cpu.to(args.device)
            pos = torch.arange(len(cpu)-1, device=args.device)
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
                def record(name, logits, coverage=None):
                    values = metrics(logits.log_softmax(-1)[None], teacher[None], ids[1:])
                    chosen = logits.argmax(-1).tolist()
                    narrow = ordered_ids(logits, candidates)[:, 0].tolist()
                    if name in ("q4", "q5", "bf8"):
                        old = controls[corpus, i, name]
                        if (chosen != old["chosen"] or narrow != old["shortlist_winner"]
                                or any(abs(values[k] - old[k]) > 1e-5 for k in values)):
                            raise ValueError(f"{corpus} {i} {name} does not reproduce E118")
                    emit(kind="arm", corpus=corpus, i=i, arm=name, **values, chosen=chosen,
                         shortlist_winner=narrow, coverage=coverage)
                record("q4", q4)
                record("bf8", teacher)
                record("q5", readout(model, step(model, h4, e, freq, 5), freq)[1])
                emit(**controls[corpus, i, "replay"])
                for mode in MODES:
                    record(mode, *sparse_step(model, layers, moments, down, a3, a4, mode, h4, e, freq))
            if i == 0:
                print(corpus, "first audited", round(perf_counter()-start, 1), flush=True)
        sync(args.device)
        emit(kind="complete", documents=len(docs), seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "books", "reference", "previous", "output"):
        p.add_argument(key, type=Path, nargs="?")
    p.add_argument("--device", default="musa")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        print(json.dumps(check()))
    else:
        run(args)
