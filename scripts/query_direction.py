"""Read a short fourth-pass history with Huginn's actual next first-block query."""

import argparse
from contextlib import contextmanager
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import transformers
from torch.nn import functional as F

from candidate_margins import documents, fingerprint
from causal_control import REV
from gate_curvature import ordered_candidates
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from return_head import coda


WINDOW = 16
ARMS = ("current", "past", "reversed")


@contextmanager
def first_attention():
    captured = []
    native = F.scaled_dot_product_attention

    def observe(q, k, v, *args, **kwargs):
        if not captured:
            captured.extend((q, k, v))
        return native(q, k, v, *args, **kwargs)

    with patch.object(F, "scaled_dot_product_attention", observe):
        yield captured


def rotated_query(attn, normalized, freqs):
    q = F.linear(normalized, attn.Wqkv.weight[:attn.chunks[0]])
    q = q.unflatten(-1, (attn.n_head, attn.head_dim))
    q = (q + attn.qk_bias[:1]).to(q.dtype)
    rotate = attn.forward.__globals__["apply_rotary_emb_complex_like"]
    return rotate(q, q, freqs_cis=freqs)[0].transpose(1, 2)


def first_query(model, state, embeds, freqs):
    block = model.transformer.core_block[0]
    x = model.transformer.adapter(torch.cat((state, embeds), dim=-1))
    return rotated_query(block.attn, block.norm_1(x), freqs)


def observations(q3, q4, q5, k, v, window=WINDOW):
    # Inputs are [heads, positions, head_dim]. Select only already observed words.
    n = k.shape[1]
    t = torch.arange(n, device=k.device)[:, None]
    indices = t - torch.arange(window, 0, -1, device=k.device)[None, :]
    valid = indices >= 0
    first = (t - window).clamp_min(0)
    reverse = (first + t - 1 - indices).masked_fill(~valid, 0)
    indices = indices.clamp_min(0)
    keys = k[:, indices].float()
    values = v[:, indices].float()

    def weights(q):
        scores = (q.float().unsqueeze(-2) * keys).sum(-1) / sqrt(q.shape[-1])
        return scores.masked_fill(~valid, -1e25).softmax(-1) * valid

    p3, p4, p5 = (weights(q) for q in (q3, q4, q5))
    directions = ((p5 - p4, values), (p4 - p3, values), (p5 - p4, v[:, reverse].float()))
    return [(p.unsqueeze(-1) * vals).sum(-2).transpose(0, 1).flatten(1) for p, vals in directions]


def check():
    g = torch.Generator().manual_seed(12513)
    q3, q4, q5, k, v = [torch.randn(3, 23, 4, generator=g) for _ in range(5)]
    actual = observations(q3, q4, q5, k, v, 5)
    for t in range(23):
        start = max(0, t - 5)
        for h in range(3):
            keys, vals = k[h, start:t], v[h, start:t]
            ps = [((keys @ q[h, t]) / 2).softmax(0) for q in (q3, q4, q5)]
            expected = ((ps[2] - ps[1]) @ vals, (ps[1] - ps[0]) @ vals, (ps[2] - ps[1]) @ vals.flip(0))
            for arm, truth in zip(actual, expected):
                torch.testing.assert_close(arm[t, h * 4:(h + 1) * 4], truth, atol=1e-6, rtol=1e-5)
    changed = v.clone()
    changed[:, 11:] *= -1000
    for a, b in zip(actual, observations(q3, q4, q5, k, changed, 5)):
        if not torch.equal(a[:12], b[:12]):
            # At t=11 the newest accessible position is 10. At t=12 it is 11.
            raise ValueError("future word affected the historical read")


@torch.inference_mode()
def run(args):
    begin = perf_counter()
    torch.set_num_threads(6)
    check()
    ref, capture = read(args.reference), read(args.capture)
    if (capture[-1]["kind"] != "complete" or ref[-1]["kind"] != "complete"
            or capture[0]["reference_sha256"] != digest(args.reference) or ref[0]["revision"] != REV
            or digest(args.books) != ref[0]["pg19_panel_sha256"]
            or digest(args.assets / "test.parquet") != ref[0]["wiki_test_sha256"]):
        raise ValueError("different native benchmark")
    docs = {(r["corpus"], r["i"]): r for r in ref if r["kind"] == "document"}
    choices = {(r["corpus"], r["i"], r["arm"]): r["chosen"] for r in ref if r["kind"] == "arm"}
    captures = {(r["corpus"], r["i"]): r for r in capture if r["kind"] == "document"}
    model, tok = load_model(args.assets / "huginn", args.device)
    model.requires_grad_(False)
    if model.config.test_time_noise:
        raise ValueError("native query depends on extra noise")
    block = model.transformer.core_block[0]
    collected, indices = [], []
    with args.output.open("x", buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r, allow_nan=False) + "\n")
        emit(kind="setup", model=REV, wiki_revision=ref[0]["wiki_revision"],
             wiki_test_sha256=ref[0]["wiki_test_sha256"], pg19_panel_sha256=ref[0]["pg19_panel_sha256"],
             capture_sha256=digest(args.capture), reference_sha256=digest(args.reference), arms=ARMS, window=WINDOW,
             device=torch.musa.get_device_name(), torch=str(torch.__version__), transformers=transformers.__version__)
        for corpus, i, meta, cpu in documents(args, tok):
            key = corpus, i
            doc, recorded = docs[key], captures[key]
            if meta != doc["meta"] or cpu[1:].tolist() != doc["labels"] or doc["token_sha256"] != recorded["token_sha256"]:
                raise ValueError("text or seed table differs")
            path = args.scratch / recorded["scratch_name"]
            if digest(path) != recorded["score_sha256"]:
                raise ValueError("early native logits differ")
            early = torch.load(path, weights_only=True, map_location="cpu")
            pos = torch.arange(len(cpu) - 1, device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(cpu[None, :-1].to(args.device), position_ids=pos)
            h = initial(model, e, doc["seed"])
            for depth in (1, 2):
                h = step(model, h, e, freq, depth)
            with first_attention() as third:
                h = step(model, h, e, freq, 3)
            with first_attention() as fourth:
                h4 = step(model, h, e, freq, 4)
            logits = coda(model, h4, freq)[0]
            if not torch.equal(logits.bfloat16().cpu(), early[4]) or logits.argmax(1).tolist() != choices[key + ("bf4",)]:
                raise ValueError("changed fourth pass")
            _, ids = ordered_candidates(logits)
            q5 = first_query(model, h4, e, freq)
            with first_attention() as fifth:
                h5 = step(model, h4, e, freq, 5)
            delta_q = q5.float() - fifth[0].float()
            relative = float(delta_q.norm() / fifth[0].float().norm())
            if relative > .02 or coda(model, h5, freq)[0].argmax(-1).tolist() != choices[key + ("bf5",)]:
                raise ValueError(f"query or native fifth differs at {key}")
            updates = observations(third[0][0], fourth[0][0], q5[0], fourth[1][0], fourth[2][0])
            directions = []
            for delta in updates:
                projected = block.attn.proj(delta.to(h.dtype)).float() * model.transformer.ln_f.weight.float()
                # Gather only the 32 already nominated vocabulary rows per position.
                scores = torch.cat([(model.lm_head.weight[words].float() * vectors[:, None]).sum(-1)
                                    for words, vectors in zip(ids.split(32), projected.split(32))])
                directions.append(scores.bfloat16().float().cpu().numpy())
            collected.append(np.stack(directions, axis=1))
            indices.append(ids.cpu().numpy().astype(np.uint16))
            emit(kind="document", corpus=corpus, i=i, positions=len(pos), token_sha256=doc["token_sha256"],
                 seed=doc["seed"], relative_q_rms=relative, max_q_abs=float(delta_q.abs().max()))
        sync(args.device)
        with args.observations.open("xb") as f:
            np.savez_compressed(f, ids=np.concatenate(indices), scores=np.concatenate(collected))
        emit(kind="complete", positions=sum(len(d) for d in indices), observations_sha256=fingerprint(args.observations),
             seconds=perf_counter() - begin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "books", "reference", "capture", "scratch", "observations", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    run(p.parse_args())
