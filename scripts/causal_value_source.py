"""Separate a query's own new value from causal, reusable earlier values in partial loops."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
import transformers

from candidate_margins import documents
from causal_control import REV
from distributed_refresh import advance, arm_result, native_observations, verify_arm, weight_statistics
from fresh_history import HistoryWriter, Plan, current_plane
from gate_curvature import ordered_candidates
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from return_head import coda


WIDTHS = {
    "narrow": ((14, 14, 14, 13), 4480),
    "wide": ((28, 27, 28, 27), 9216),
    "subsidized": ((28, 27, 28, 27), 11040),
}
SOURCES = {
    "narrow": ("anchor_native", "all_native", "anchor", "self", "past", "all"),
    "wide": ("anchor_native", "all_native", "anchor", "self", "past", "all", "near", "far", "lag"),
    "subsidized": ("actual_kv",),
}


def reference_query(attn, x, anchor, q, t, head, mode):
    """Build the prefix separately for one physical head, in double precision on CPU."""
    keys, values = (a[0, head, :t + 1].cpu().double() for a in anchor)
    rows = attn.Wqkv.weight.narrow(0, 2 * attn.chunks[0] + head * attn.head_dim, attn.head_dim)
    new = F.linear(x[0, :t + 1], rows).cpu().double()
    mixed = values.clone()
    for s in range(t + 1):
        age = t - s
        if mode == "lag" and s > 0 and age > 0:
            mixed[s] += new[s - 1] - values[s - 1]
        elif (mode == "all" or (mode == "self" and age == 0) or (mode == "past" and age > 0)
              or (mode == "near" and 1 <= age <= 8) or (mode == "far" and age > 8)):
            mixed[s] = new[s]
    scores = (keys @ q[0, head, t].cpu().double()) * attn.head_dim**-0.5
    return scores.softmax(0) @ mixed


class ValueSource:
    def __init__(self, mode, audit):
        self.mode = mode
        self.audit = audit
        self.errors = []
        self.parts = []

    def __call__(self, layer, attn, x, freq, anchor, q, reading):
        key, value = anchor
        mode = self.mode
        length = x.shape[1]
        positions = torch.arange(length, device=x.device)
        age = positions[:, None] - positions[None, :]
        unmasked = (q.float() @ key.float().transpose(-1, -2)) * attn.head_dim**-0.5
        probability = unmasked.masked_fill(age < 0, float("-inf")).softmax(-1)
        response = probability @ value.float()
        if mode != "anchor":
            new = current_plane(attn, x, freq, "v")
            delta = new.float() - value.float()
            regions = {"self": age == 0, "past": age > 0, "near": (age > 0) & (age <= 8), "far": age > 8}
            if mode == "all":
                complete = probability @ delta
                change = complete
                # All components are measured on exactly this path before its state changes.
                mask = reading.transpose(1, 2)
                pieces, moments = [], []
                for category in ("self", "near", "far"):
                    p = probability * regions[category]
                    piece = p @ delta
                    pieces.append(piece)
                    moments.extend(((p.sum(-1) * mask).sum(), (piece.square().sum(-1) * mask).sum()))
                residual = sum(pieces) - complete
                moments.extend(((complete.square().sum(-1) * mask).sum(),
                                (residual.square().sum(-1) * mask).sum(), mask.sum()))
                self.parts.append(torch.stack(moments).cpu().double().tolist())
            else:
                if mode == "lag":
                    delta = torch.cat((torch.zeros_like(delta[:, :, :1]), delta[:, :, :-1]), dim=2)
                p = probability * regions["past" if mode == "lag" else mode]
                change = p @ delta
            response = response + change
        response = response.to(q.dtype)
        if self.audit:
            for t in (0, min(41, length - 1)):
                head = int(reading[0, t].nonzero()[0, 0])
                expected = reference_query(attn, x, anchor, q, t, head, mode)
                relative = float((response[0, head, t].cpu().double() - expected).norm() / expected.norm().clamp_min(1e-8))
                if relative > 0.015:
                    raise ValueError(f"independent prefix mismatch at {(layer, t, head, mode, relative)}")
                self.errors.append(relative)
        return response


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(6)
    reference, previous = read(args.reference), read(args.previous)
    setup = reference[0]
    if (reference[-1]["kind"] != "complete" or previous[-1]["kind"] != "complete" or setup["revision"] != REV
            or previous[0]["reference_sha256"] != digest(args.reference)
            or digest(args.assets / "test.parquet") != setup["wiki_test_sha256"]
            or digest(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("different source panel or model")
    docs = {(r["corpus"], r["i"]): r for r in reference if r["kind"] == "document"}
    saved = {(r["corpus"], r["i"], r["arm"]): r for r in previous if r["kind"] == "arm"}
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    blocks = model.transformer.core_block
    stats = [weight_statistics(block) for block in blocks]
    positions = 0
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"], wiki_test_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"], reference_sha256=digest(args.reference),
             previous_sha256=digest(args.previous), device=torch.musa.get_device_name(), torch=str(torch.__version__),
             transformers=transformers.__version__, widths=WIDTHS, sources=SOURCES, matrix_bytes=previous[0]["matrix_bytes"])
        for corpus, i, meta, cpu in documents(args, tokenizer):
            doc = docs[corpus, i]
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            labels = cpu[1:].to(args.device)
            if token_hash != doc["token_sha256"] or doc["meta"] != meta or doc["labels"] != labels.tolist():
                raise ValueError("different text or labels")
            def event(**row):
                emit(corpus=corpus, i=i, **row)
            e, freq, h4, kv, states0, native = native_observations(model, cpu, doc["seed"], args.device)
            pair = ordered_candidates(native[4])[1][:, :2]
            teacher = native[8].log_softmax(-1)
            prob = teacher.exp()
            event(kind="document", seed=doc["seed"], token_sha256=token_hash, labels=labels.tolist(), pair=pair.tolist())
            for depth, logits in native.items():
                name = f"native{depth}"
                measures = arm_result(logits, teacher, prob, pair, labels)
                verify_arm(measures, saved[corpus, i, name], (corpus, i, name))
                event(kind="arm", arm=name, **measures)
            for width, (heads, neurons) in WIDTHS.items():
                for source in SOURCES[width]:
                    h, states = h4, states0
                    for steps in (1, 2):
                        reader, response = None, None
                        if source in ("all_native", "actual_kv"):
                            components = "v" if source == "all_native" else "kv"
                            reader = HistoryWriter(Plan(components, False, neurons), audit=False)
                        elif source != "anchor_native":
                            response = ValueSource(source, audit=i == 0)
                        h, states, _, _ = advance(blocks, model.transformer.adapter, e, h, freq, kv, states, stats, "spread",
                                                  history_reader=reader, ffn_count=neurons, head_counts=heads,
                                                  attention_response=response)
                        measures = arm_result(coda(model, h, freq)[0], teacher, prob, pair, labels)
                        if width == "narrow" and source in ("anchor_native", "all_native"):
                            old = "new_v" if source == "all_native" else "anchor"
                            verify_arm(measures, saved[corpus, i, f"{old}{steps}"], (corpus, i, old, steps))
                        name = f"{width}_{source}{steps}"
                        event(kind="arm", arm=name, **measures)
                        if response is not None and (response.errors or response.parts):
                            event(kind="geometry", arm=name, physical_errors=response.errors,
                                  contributions=response.parts)
            positions += len(labels)
        sync(args.device)
        if positions != 3584 or out.tell() > 8 * 2**20:
            raise ValueError("changed position count or evidence above budget")
        emit(kind="complete", documents=len(docs), positions=positions, seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "books", "reference", "previous", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="musa")
    run(parser.parse_args())
