"""Capture true continuations and the strict-past routes available at a four-loop anchor."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from antithetic_loop_capture import head_input
from candidate_branch_capture import document_data, unpack
from candidate_margins import FourBit
from causal_control import REV, TRAIN_HASH
from folded_gate_capture import packed
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights, WEIGHTS
from midpoint_response import token_digest
from quantized_membership_capture import selected_metrics


def last_anchor(model, h, e, freq):
    calls, result, check = [], [], []
    native = F.scaled_dot_product_attention
    def observe(q, k, v, *args, **kwargs):
        calls.append(q.shape[1])
        if len(calls) == len(model.transformer.core_block):
            scores = (q.float() @ k.float().transpose(-1, -2)) * q.shape[-1]**-.5
            n = q.shape[2]
            future = torch.ones((n, n), dtype=torch.bool, device=q.device).triu(1)
            p = scores.masked_fill(future, -torch.inf).softmax(-1)
            t = n // 2
            direct = ((k[0, 0, :t+1].cpu().double() @ q[0, 0, t].cpu().double()) * q.shape[-1]**-.5).softmax(0)
            check.append(float((direct - p[0, 0, t, :t+1].cpu().double()).abs().max()))
            p.diagonal(dim1=-2, dim2=-1).zero_()
            result.append(p[0].bfloat16())
        return native(q, k, v, *args, **kwargs)
    with patch.object(F, "scaled_dot_product_attention", observe):
        h4 = step(model, h, e, freq, 4)
    if calls != [55]*4 or len(result) != 1 or check[0] > 2e-5:
        raise ValueError(f"Unexpected causal attention: {calls}, {check}")
    return h4, result[0], check[0]


@torch.inference_mode()
def main(args):
    started = perf_counter()
    archive, previous = read(args.features), read(args.prior)
    setup = archive[0]
    ref = np.load(args.rows, allow_pickle=False)
    if (setup["revision"] != REV or previous[-1]["rows_sha"] != digest(args.rows)
            or setup["merged_sha256"] != WEIGHTS or digest(args.train) != TRAIN_HASH
            or digest(args.books) != setup["books_sha256"] or digest(args.assets/"test.parquet") != setup["test_sha256"]
            or setup["schedule"] != previous[0]["gains"]):
        raise ValueError("Different teachers, data, or anchor")
    model, tok = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    stock = FourBit(model)
    merged = MergedWeights(model, args.checkpoint)
    with merged.apply():
        adapted = FourBit(model)
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    total, count = 0, 0
    with (args.out/"capture.jsonl").open("x", buffering=1) as log:
        def emit(**r):
            log.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"], train_sha=TRAIN_HASH,
             test_sha=setup["test_sha256"], pg_sha=setup["books_sha256"], merged_sha=WEIGHTS,
             gains=setup["schedule"], torch=str(torch.__version__), transformers=transformers.__version__,
             card=torch.musa.get_device_name(), hashes={str(p): digest(p) for p in
             (args.prior, args.rows, args.features, args.protocol, Path(__file__))})
        for rec, (d, i, meta, ids) in zip(archive[1:-1], document_data(args, tok), strict=True):
            past = args.old / rec["file"]
            if ((d, i, meta, token_digest(ids)) != (rec["domain"], rec["i"], rec["meta"], rec["token_sha256"])
                    or digest(past) != rec["raw_sha256"]):
                raise ValueError("Different calibration or test prefix")
            pos = torch.arange(len(ids)-1, device="musa")
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(ids[None, :-1].to("musa"), position_ids=pos)
            h = initial(model, e, rec["seed"])
            with merged.apply(), adapted.apply():
                for depth, gain in enumerate(setup["schedule"][:3], 1):
                    h = step(model, h, e * gain, freq, depth)
                h4, prob, audit = last_anchor(model, h, e * setup["schedule"][3], freq)
            shallow = head_input(model, h4, freq)[0]
            with np.load(past, allow_pickle=False) as original:
                if not np.array_equal(packed(shallow), original["shallow"]):
                    raise ValueError("Full four-loop head input changed")
                bf8 = original["teacher"]
            raw = dict(e=packed(e[0]), h3=packed(h[0]), h4=packed(h4[0]), prob=packed(prob), bf8=bf8,
                       label=ids[1:].numpy().astype(np.int32))
            h = h4
            with stock.apply():
                for t in range(5, 9):
                    h = step(model, h, e, freq, t)
                    if t >= 6:
                        raw[f"y{t}"] = packed(head_input(model, h, freq)[0])
                    if t == 6:
                        raw["h6"] = packed(h[0])
            mask = (ref["domain"] == d) & (ref["document"] == i)
            error = 0.
            if mask.any():
                at = torch.from_numpy(ref["position"][mask].astype(np.int64)).to("musa")
                teacher = model.lm_head(unpack(bf8, "musa")).float()[at].log_softmax(-1)
                score = model.lm_head(unpack(raw["y6"], "musa")).float()[at]
                measures = selected_metrics(score, teacher, ids[1:].to("musa")[at])
                np.testing.assert_array_equal(measures["top"], ref["M4U_6__top"][mask])
                for key in ("kl", "nll"):
                    error = max(error, float(np.abs(measures[key] - ref["M4U_6__"+key][mask]).max()))
                if error > 2e-5:
                    raise ValueError(f"Two-loop endpoint differs by {error}")
            dest = args.scratch / rec["file"]
            with dest.open("xb") as f:
                np.savez(f, **raw)
            count += len(pos)
            total += dest.stat().st_size
            peak = torch.musa.max_memory_allocated()
            if peak > 23*2**30 or total > 1.6*2**30:
                raise MemoryError("Registered capture budget exceeded")
            emit(kind="document", domain=d, i=i, meta=meta, seed=rec["seed"], token_sha=rec["token_sha256"],
                 positions=len(pos), file=dest.name, sha=digest(dest), attention_error=audit, reference_error=error)
        if count != 12032:
            raise ValueError("Incomplete panel")
        sync("musa")
        emit(kind="complete", positions=count, bytes=total, peak_bytes=peak, seconds=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "train", "books", "checkpoint", "features", "old", "prior", "rows", "protocol", "scratch", "out"):
        p.add_argument(key, type=Path)
    main(p.parse_args())
