"""Audit packed GEMVs and time full recurrent single-stream decoding with its own KV."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers
import triton

from decode import ContiguousKV, run_token
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from midpoint_response import token_digest
from packed_column_matvec import PackedMatrix
from progressive_column_refresh import Refinement, nested_centers


def byte_count(t):
    return t.numel() * t.element_size()


def relative(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def batches(fn, vectors):
    fn(vectors[0])
    sync("musa")
    result = []
    for _ in range(5):
        start = perf_counter()
        for x in vectors:
            fn(x)
        sync("musa")
        result.append((perf_counter() - start) * 1000 / len(vectors))
    return result


def audit(matrix, name):
    ref = Refinement(matrix.module, name, nested_centers())
    ref.reset("event", 4, False)
    torch.musa.manual_seed(17302)
    anchor = torch.randn((1, 1, matrix.n), device="musa")
    vectors = [(anchor + .3 * torch.randn_like(anchor)).bfloat16() for _ in range(3)]
    matrix.mode = "event"
    differences = []
    for i, x in enumerate(vectors, 1):
        ref.depth = i
        target = ref(x)
        event = matrix(x)
        q4 = matrix.multiply(x, x, matrix.mask, 0)
        differences.append(dict(q4=relative(q4, F.linear(x, ref.banks["q4"])), event=relative(event, target)))
    norm_difference = relative(matrix.norm, ref.norm)
    matrix.last.copy_(vectors[0].view(-1))
    fixed_dx = matrix.select(vectors[1])
    fixed_mask = matrix.mask.clone()
    timed = {
        "dense_q4": batches(lambda x: F.linear(x, ref.banks["q4"]), vectors),
        "packed_q4": batches(lambda x: matrix.multiply(x, x, matrix.mask, 0), vectors),
        "event_given_selection": batches(lambda x: matrix.multiply(x, fixed_dx, fixed_mask, 2), vectors),
        "event_with_selection": batches(matrix, vectors),
        "select_only": batches(matrix.select, vectors),
    }
    return dict(name=name, shape=[matrix.m, matrix.n], errors=differences, norm_error=norm_difference,
                selected_columns=int(fixed_mask.sum()), milliseconds=timed)


ARMS = {"q4_14": ("q4", 14), "q4_16": ("q4", 16), "bf16_16": ("native", 16), "event25_16": ("event", 16)}


def decode_arm(model, matrices, arm, row):
    mode, depth = ARMS[arm]
    torch.manual_seed(row["seed"])
    torch.musa.manual_seed(row["seed"])
    capacity = 13
    cache = ContiguousKV(capacity)
    pos = [torch.tensor([i], device="musa") for i in range(capacity)]
    inputs = [torch.tensor([[word]], device="musa") for word in row["tokens"][:7]]
    outputs, matched, times = [], [], []
    shape = model.transformer.wte.weight.new_empty(1, 1, model.config.n_embd)
    with ExitStack() as hooks:
        if mode != "native":
            for mat in matrices:
                mat.mode = mode
                hooks.enter_context(patch.object(mat.module, "forward", mat))
        for i in range(capacity):
            sync("musa")
            start = perf_counter()
            if mode == "event":
                for mat in matrices:
                    mat.first = True
            token = inputs[i] if i < 7 else winner.view(1, 1)
            h = model.initialize_state(shape)
            logits = run_token(model, token, h, pos[i], cache, depth)
            winner = logits.argmax(dim=-1)
            sync("musa")
            times.append(1000 * (perf_counter() - start))
            outputs.append(int(winner))
            if 4 <= i < 7:
                matched.append(logits[0].float().log_softmax(-1).cpu())
    return dict(arm=arm, depth=depth, corpus=row["corpus"], i=row["i"], input_prefix=row["tokens"][:7],
                seed=row["seed"], output_ids=outputs, warm_ms=times[:4], forced_ms=times[4:7],
                greedy_ms=times[7:], cache_bytes=cache.bytes()), torch.stack(matched)


@torch.inference_mode()
def main(args):
    began = perf_counter()
    rows = read(args.reference)
    docs = [r for r in rows if r["kind"] == "document" and r["corpus"] in ("wiki_test", "pg19") and r["i"] == 4]
    if rows[-1]["kind"] != "complete" or len(docs) != 2:
        raise ValueError("source panel changed")
    model, _ = load_model(args.assets / "huginn", "musa")
    path = Path(__file__)
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, allow_nan=False) + "\n")
        emit(kind="setup", torch=str(torch.__version__), transformers=transformers.__version__, triton=triton.__version__,
             card=torch.musa.get_device_name(), revision=rows[0]["revision"], wiki_revision=rows[0]["wiki_revision"],
             reference_sha256=digest(args.reference), protocol_sha256=digest(args.protocol), script_sha256=digest(path),
             kernel_sha256=digest(path.with_name("packed_column_matvec.py")), docs=[r["token_sha256"] for r in docs])
        matrices = []
        for i, block in enumerate(model.transformer.core_block):
            for tag, module in (("qkv", block.attn.Wqkv), ("attn_out", block.attn.proj),
                                ("gate_value", block.mlp.fc), ("mlp_out", block.mlp.proj)):
                matrix = PackedMatrix(module)
                matrices.append(matrix)
                if i == 0:
                    measured = audit(matrix, tag)
                    emit(kind="micro", **measured)
                    if max(max(x.values()) for x in measured["errors"]) > .02:
                        raise ValueError(f"packed arithmetic outside declared tolerance for {tag}")
            if torch.musa.max_memory_allocated() > 40 * 2**30:
                raise MemoryError("exceeded the experimental card limit")
        sync("musa")
        sizes = {f: sum(byte_count(getattr(m, f)) for m in matrices)
                 for f in ("packed", "high", "low", "scales", "norm", "last", "residual", "next_residual", "mask", "partial", "extra")}
        emit(kind="prepared", seconds=perf_counter() - began, sizes=sizes, peak=torch.musa.max_memory_allocated())
        for i, row in enumerate(docs):
            if token_digest(torch.tensor(row["tokens"])) != row["token_sha256"]:
                raise ValueError("changed prompt")
            readings = {}
            order = list(ARMS) if i == 0 else list(reversed(ARMS))
            for arm in order:
                details, readings[arm] = decode_arm(model, matrices, arm, row)
                emit(kind="decode", **details)
            teacher = readings["q4_16"]
            for arm, outputs in readings.items():
                emit(kind="matched", corpus=row["corpus"], arm=arm, q4_kl=(teacher.exp()*(teacher - outputs)).sum(-1).tolist(),
                     q4_same=teacher.argmax(-1).eq(outputs.argmax(-1)).tolist())
        emit(kind="complete", seconds=perf_counter() - began, peak=torch.musa.max_memory_allocated())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "reference", "protocol", "output"):
        parser.add_argument(field, type=Path)
    main(parser.parse_args())
