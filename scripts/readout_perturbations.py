"""Measure centered current-token Coda responses with native prefix K/V held fixed."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from candidate_margins import documents
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from return_head import coda


def sum_attention(model, h, e, freq, depth):
    before, after, final = [], [], []
    with ExitStack() as stack:
        for block in model.transformer.core_block:
            stack.callback(block.register_forward_pre_hook(lambda m, a: before.append(a[0])).remove)
            stack.callback(block.norm_2.register_forward_hook(lambda m, a, out: after.append(out)).remove)
            stack.callback(block.register_forward_hook(lambda m, a, out: final.append(out)).remove)
        result = step(model, h, e, freq, depth)
    if len(before) != 4 or result is not final[-1]:
        raise RuntimeError("unexpected Core structure")
    attn = sum(a.float() - b.float() for a, b in zip(after, before, strict=True))
    ff = sum(f.float() - a.float() for f, a in zip(final, after, strict=True))
    error = float((before[0].float() + attn + ff - result.float()).abs().max())
    if error > 2e-5:
        raise ValueError(f"block updates did not telescope: {error}")
    return result, attn, error


def orthogonal(x, base):
    return x - base * ((x * base).sum(-1, keepdim=True) / base.square().sum(-1, keepdim=True).clamp_min(1e-12))


def directions(h3, h4, a3, a4, at):
    b = (h4.float() - h3.float()).index_select(1, at)
    a = orthogonal((a4 - a3).index_select(1, at), b)
    rng = torch.Generator(device="cpu").manual_seed(149103)
    signs = (2 * torch.randint(2, (b.size(2),), generator=rng) - 1).to(b.device)
    wrong = orthogonal(a * signs, b)
    r = 0.5 * torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    hs = h4.index_select(1, at)
    batches = [hs]
    checks = {}
    for name, v in (("endpoint", b), ("attention", a), ("scrambled", wrong)):
        shift = v * (r / v.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        if name != "endpoint":
            checks[name] = float(F.cosine_similarity(b, shift, dim=-1).abs().max())
        batches.extend([(hs.float() + shift).to(hs.dtype), (hs.float() - shift).to(hs.dtype)])
    if max(checks.values()) > 1e-4:
        raise ValueError("direction is not orthogonal to endpoint")
    return torch.cat(batches), checks


def coda_history(model, h4, freq):
    native = F.scaled_dot_product_attention
    history = []
    def record(q, k, v, *args, **kwargs):
        history.append((k, v))
        return native(q, k, v, *args, **kwargs)
    with patch.object(F, "scaled_dot_product_attention", record):
        logits = coda(model, h4, freq)[0]
    if len(history) != len(model.transformer.coda):
        raise RuntimeError("expected one KV pair per native Coda layer")
    return logits, history


def reader_logits(model, states, at, history, audit):
    layer = 0
    errors = []
    def attend(q, k, v, *args, **kwargs):
        nonlocal layer
        base_k, base_v = history[layer]
        layer += 1
        q, k, v = q.float(), k.float(), v.float()
        base_k, base_v = base_k.float(), base_v.float()
        scale = q.size(-1) ** -0.5
        score = (q @ base_k.transpose(-2, -1)) * scale
        indices = torch.arange(len(at), device=at.device)
        score[:, :, indices, at] = (q * k).sum(-1) * scale
        future = torch.arange(base_k.size(2), device=at.device)[None, :] > at[:, None]
        prob = score.masked_fill_(future, -torch.inf).softmax(-1)
        # Replace both the current key in the denominator and its value in the numerator.
        result = prob @ base_v + prob[:, :, indices, at].unsqueeze(-1) * (v - base_v.index_select(2, at))
        if audit:
            for row in (0, len(at) - 1):
                pos = int(at[row])
                lane = states.shape[0] - 1
                trial = slice(lane, lane + 1)
                krow = torch.cat([base_k[:, :, :pos], k[trial, :, row:row+1]], dim=2)
                vrow = torch.cat([base_v[:, :, :pos], v[trial, :, row:row+1]], dim=2)
                direct = ((q[trial, :, row:row+1] @ krow.transpose(-2, -1)) * scale).softmax(-1) @ vrow
                err = (result[trial, :, row:row+1] - direct).norm() / direct.norm().clamp_min(1e-12)
                errors.append(float(err))
        return result.to(states.dtype)
    freq = model.freqs_cis.index_select(1, at)
    with patch.object(F, "scaled_dot_product_attention", attend):
        scores = coda(model, states, freq)
    if layer != len(history) or max(errors, default=0.) > 2e-5:
        raise ValueError(f"current-token history validation failed: {errors}")
    return scores, errors


@torch.inference_mode()
def run(args):
    started = perf_counter()
    cap, panel = read(args.capture), read(args.panel)
    capdocs = {(r["corpus"], r["i"]): r for r in cap if r["kind"] == "document"}
    meta = {(r["corpus"], r["i"]): r for r in panel if r["kind"] == "document"}
    if (cap[0]["panel_sha256"] != digest(args.panel) or digest(args.assets / "test.parquet") != cap[0]["wiki_test_sha256"]
        or digest(args.books) != cap[0]["pg19_panel_sha256"]):
        raise ValueError("panel identities changed")
    model, tok = load_model(args.assets / "huginn", args.device)
    args.scratch.mkdir(parents=True, exist_ok=True)
    count, disk = 0, 0
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=cap[0]["revision"], wiki_revision=cap[0]["wiki_revision"],
             wiki_test_sha256=cap[0]["wiki_test_sha256"], pg19_panel_sha256=cap[0]["pg19_panel_sha256"],
             capture_sha256=digest(args.capture), panel_sha256=digest(args.panel), torch=str(torch.__version__),
             transformers=transformers.__version__, device=torch.musa.get_device_name(), sign_seed=149103,
             lanes=["zero", "endpoint+", "endpoint-", "attention+", "attention-", "scrambled+", "scrambled-"])
        for corpus, i, source, cpu in documents(args, tok):
            doc, prior = meta[corpus, i], capdocs[corpus, i]
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if doc["meta"] != source or token_hash != prior["token_sha256"] or prior["seed"] != doc["seed"]:
                raise ValueError("input window differs")
            archive = args.old_scratch / prior["file"]
            if digest(archive) != prior["file_sha256"]:
                raise ValueError("source score archive differs")
            with np.load(archive, allow_pickle=False) as pack:
                original = pack["bits"][::2]
            positions = prior["positions"][::2]
            at = torch.tensor(positions, device=args.device)
            pos = torch.arange(len(cpu) - 1, device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(cpu[None, :-1].to(args.device), position_ids=pos)
            h = initial(model, e, doc["seed"])
            for depth in (1, 2):
                h = step(model, h, e, freq, depth)
            h3, a3, err3 = sum_attention(model, h, e, freq, 3)
            h4, a4, err4 = sum_attention(model, h3, e, freq, 4)
            native, history = coda_history(model, h4, freq)
            native = native.index_select(0, at)
            bits = native.bfloat16().cpu().view(torch.int16).numpy().view(np.uint16)
            if not np.array_equal(bits, original[:, 1]):
                raise ValueError(f"native vocabulary differs at {corpus}/{i}")
            states, orth = directions(h3, h4, a3, a4, at)
            logits, audit = reader_logits(model, states, at, history, i == 0)
            native_lp = native.log_softmax(-1)
            error = (native_lp.exp() * (native_lp - logits[0].log_softmax(-1))).sum(-1)
            path = args.scratch / f"{corpus}-{i:02d}.npy"
            with path.open("xb") as f:
                np.save(f, logits.bfloat16().cpu().view(torch.int16).numpy().view(np.uint16))
            disk += path.stat().st_size
            count += len(at)
            emit(kind="document", corpus=corpus, i=i, seed=doc["seed"], token_sha256=token_hash,
                 positions=positions, file=path.name, file_sha256=digest(path), old_file=prior["file"],
                 old_sha256=prior["file_sha256"], telescope=[err3, err4], orthogonality=orth,
                 explicit_history_relative=audit, zero_kl=error.tolist(),
                 zero_matches=int((logits[0].argmax(-1) == native.argmax(-1)).sum()))
        if count != 448 or disk > 550 * 2**20:
            raise ValueError("unexpected panel size")
        sync(args.device)
        emit(kind="complete", positions=count, disk_bytes=disk, seconds=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "books", "capture", "panel", "old_scratch", "scratch", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--device", default="musa")
    run(p.parse_args())
