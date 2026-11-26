"""Measure every eight-word group schedule and every possible length of a completed deep prefix."""

import argparse
from contextlib import contextmanager
import gzip
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers

from candidate_margins import documents
from causal_control import REV
from deep_source_rows import BATCH, LENGTH, consumer, controls, extra
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from midpoint_response import token_digest
from return_head import coda


def group_rows(group_mask, endpoints=False):
    row_bits = 128 if endpoints else 255
    return sum(row_bits << (8 * j) for j in range(8) if group_mask & (1 << j))


def measures(logits, teacher, labels):
    lp = logits.log_softmax(-1)
    indices = labels[None, :, None].expand(lp.shape[0], -1, -1)
    return dict(kl=(teacher.exp() * (teacher - lp)).sum(-1).tolist(),
                nll=(-lp.gather(-1, indices).squeeze(-1)).tolist(),
                chosen=logits.argmax(-1).tolist())


def masked_midpoints(model, mid, e, freq, fallback, masks):
    selected = torch.tensor([[(bits >> j) & 1 for j in range(LENGTH)] for bits in masks],
                            dtype=torch.bool, device=e.device)
    take_kv = selected[:, None, :, None]
    native = F.scaled_dot_product_attention
    old = iter(fallback)

    def attend(q, k, v, *args, **kwargs):
        old_k, old_v = next(old)
        return native(q, torch.where(take_kv, k, old_k), torch.where(take_kv, v, old_v), *args, **kwargs)

    state = mid.expand(len(masks), -1, -1).contiguous()
    with patch.object(F, "scaled_dot_product_attention", attend):
        deep = extra(model, state, e.expand_as(state).contiguous(), freq)
    if next(old, None) is not None:
        raise ValueError("missing producer layer")
    return torch.where(selected[:, :, None], deep, state)


@contextmanager
def literal_cache(storage, positions, device):
    """Overwrite only actual rows at one model layer and attend separately to each causal prefix."""
    native = F.scaled_dot_product_attention
    at = torch.tensor(positions, device=device)
    calls = 0

    def attend(q, k, v, *args, **kwargs):
        nonlocal calls
        if storage[calls] is None:
            shape = (1, k.shape[1], LENGTH, k.shape[-1])
            storage[calls] = (k.new_zeros(shape), v.new_zeros(shape))
        keys, values = storage[calls]
        calls += 1
        keys.index_copy_(2, at, k)
        values.index_copy_(2, at, v)
        parts = [native(q[:, :, j:j+1].contiguous(), keys[:, :, :t+1].contiguous(),
                        values[:, :, :t+1].contiguous(), is_causal=False)
                 for j, t in enumerate(positions)]
        return torch.cat(parts, dim=2)

    with patch.object(F, "scaled_dot_product_attention", attend):
        yield
    if calls != len(storage):
        raise ValueError("wrong number of replay cache writes")


def stream(model, mid, e, freq, fallback, events, complete_prefix):
    production = [(k.clone(), v.clone()) for k, v in fallback]
    consumption = [None] * 8
    last = -1
    logits = []
    for t in range(LENGTH):
        update = t in events
        start = (last + 1 if complete_prefix else t - 7) if update else t
        pos = list(range(start, t + 1))
        hidden = mid[:, start:t+1].contiguous()
        inputs = e[:, start:t+1].contiguous()
        angles = freq[:, start:t+1].contiguous()
        if update:
            with literal_cache(production, pos, e.device):
                hidden = extra(model, hidden, inputs, angles)
            last = t
        with literal_cache(consumption, pos, e.device):
            out = consumer(model, hidden, inputs, angles)
        logits.append(out[:, -1])
    return torch.stack(logits, dim=1)


@torch.inference_mode()
def run(args):
    start = perf_counter()
    old = read(args.previous)
    docs = {(r["corpus"], r["i"]): r for r in old if r["kind"] == "document"}
    native = {(r["corpus"], r["i"], r["arm"]): r for r in old if r["kind"] == "arm"}
    if (len(docs) != 8 or old[0]["revision"] != REV or old[-1].get("positions") != 512
            or digest(args.books) != old[0]["pg19_panel_sha256"]
            or digest(args.assets/"test.parquet") != old[0]["wiki_test_sha256"]):
        raise ValueError("source or data revision changed")
    masks = {group_rows(m) for m in range(256)} | {(1 << n) - 1 for n in range(LENGTH+1)}
    masks |= {group_rows(m, True) for m in range(256) if m.bit_count() <= 2 or m in (85, 170, 255)}
    masks = sorted(masks)
    model, tok = load_model(args.assets/"huginn", args.device)
    count = 0
    with gzip.open(args.output, "xt", encoding="utf-8", compresslevel=3) as out:
        def emit(**data):
            out.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")

        emit(kind="setup", revision=REV, wiki_revision=old[0]["wiki_revision"],
             wiki_test_sha256=old[0]["wiki_test_sha256"], pg19_panel_sha256=old[0]["pg19_panel_sha256"],
             previous_sha256=digest(args.previous), protocol_sha256=digest(args.protocol),
             mask_count=len(masks), torch=str(torch.__version__), transformers=transformers.__version__,
             device=torch.musa.get_device_name(), batch=BATCH, length=LENGTH)
        for corpus, i, meta, cpu in documents(args, tok):
            if (corpus, i) not in docs:
                continue
            doc = docs[corpus, i]
            if (meta != doc["meta"] or token_digest(cpu) != doc["source_token_sha256"]
                    or token_digest(cpu[:LENGTH+1]) != doc["prefix_token_sha256"]):
                raise ValueError("document identity changed")
            e, freq, ends, mids, fallback, reader = controls(model, cpu, doc["seed"], args.device)
            labels = cpu[1:LENGTH+1].to(args.device)
            teacher = coda(model, ends[8], freq)[0].log_softmax(-1)

            def event(**row):
                emit(corpus=corpus, i=i, **row)

            for depth in (5, 6, 7, 8):
                result = measures(coda(model, ends[depth], freq), teacher, labels)
                ref = native[corpus, i, f"native{depth}"]
                if (result["chosen"][0] != ref["chosen"]
                        or max(abs(a-b) for k in ("kl","nll") for a,b in zip(result[k][0],ref[k],strict=True)) > 1e-6):
                    raise ValueError(f"native {depth} not reproduced")
            q, k = reader
            indices = torch.arange(LENGTH, device=e.device)
            dots = q.float() @ k.float().transpose(-1, -2) / sqrt(q.shape[-1])
            w = dots.masked_fill(indices[None, :] > indices[:, None], -torch.inf).softmax(-1).mean(1)[0]
            move = (mids[4].float()-mids[3].float()).norm(dim=-1) / mids[4].float().norm(dim=-1)
            event(kind="document", meta=meta, seed=doc["seed"], prefix_token_sha256=doc["prefix_token_sha256"],
                  labels=labels.tolist(), movement=move[0].tolist(), shallow_attention=w.tolist())
            for first in range(0, len(masks), BATCH):
                batch = masks[first:first+BATCH]
                padded = batch + [batch[-1]] * (BATCH-len(batch))
                mid = masked_midpoints(model, mids[4], e, freq, fallback, padded)
                logits = consumer(model, mid, e.expand_as(mid).contiguous(), freq)
                result = measures(logits, teacher, labels)
                for lane, bits in enumerate(batch):
                    event(kind="static", mask=format(bits,"016x"), **{k:v[lane] for k,v in result.items()})
            if i == 0:
                for name, events in (("groups", [15,39]), ("prefix", [3,8,20,39,52])):
                    actual = stream(model, mids[4], e, freq, fallback, events, name=="prefix")
                    result = measures(actual, teacher, labels)
                    event(kind="literal", mode=name, events=events, **{k:v[0] for k,v in result.items()})
            out.flush()
            count += LENGTH
            print(f"{corpus}/{i} {count} positions, {perf_counter()-start:.1f}s", flush=True)
        sync(args.device)
        if count != 512 or args.output.stat().st_size > 12*2**20:
            raise ValueError("panel or evidence budget differs")
        emit(kind="complete", positions=count, seconds=perf_counter()-start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "books", "previous", "protocol", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--device", default="musa")
    run(ap.parse_args())
