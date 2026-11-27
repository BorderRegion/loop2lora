"""Measure ordinary deployment controls and replay the exact 16-round projection outputs."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F

from huginn_runtime import load_model
from logit_direction import digest, read
from packed_column_decode import ARMS, byte_count, decode_arm, relative
from packed_column_matvec import PackedMatrix
from progressive_column_refresh import Refinement, nested_centers


def same_columns(matrix, ref):
    torch.musa.manual_seed(17302)
    base = torch.randn((1, 1, matrix.n), device="musa")
    vectors = [(base + .3 * torch.randn_like(base)).bfloat16() for _ in range(3)]
    matrix.mode = "event"
    ref.reset("event", 4, False)
    result = []
    for i, x in enumerate(vectors, 1):
        ref.depth = i
        if i > 1:
            diff = x.float() - ref.z.float()
            keys = diff.abs() * ref.norm
            best = keys.topk(matrix.n // 4, dim=-1, sorted=False).indices
            target_mask = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, best, True)
        original = ref(x)
        packed = matrix(x)
        coarse = F.linear(x, ref.banks["coarse"]).float()
        if i == 1:
            fine = F.linear(x, ref.banks["q4"])
            running = fine.float() - coarse
            last = x.clone()
            count = 0
        else:
            mask = matrix.mask.view_as(x)
            delta = (x.float() - last.float()).masked_fill(~mask, 0).bfloat16()
            running += F.linear(delta, ref.banks["residual"]).float()
            last = torch.where(mask, x, last)
            count = int((target_mask != mask).sum())
        result.append(dict(step=i, different_mask_coordinates=count, reference_error=relative(packed, original),
                           same_mask_error=relative(packed, (coarse + running).bfloat16())))
    return result


class ProjectionTrace:
    def __init__(self, module):
        self.forward = module.forward
        self.values = []
        self.index = 0

    def record(self, x):
        output = self.forward(x)
        self.values.append(output.clone())
        return output

    def replay(self, x):
        output = self.values[self.index]
        self.index += 1
        return output


@torch.inference_mode()
def main(args):
    start = perf_counter()
    source = read(args.panel)
    earlier = read(args.packed)
    if earlier[-1]["kind"] != "complete" or earlier[0]["reference_sha256"] != digest(args.panel):
        raise ValueError("incomplete or mismatched previous evidence")
    docs = [r for r in source if r["kind"] == "document" and r["corpus"] in ("pg19", "wiki_test") and r["i"] == 4]
    if [r["token_sha256"] for r in docs] != earlier[0]["docs"]:
        raise ValueError("source tokens changed")
    model, _ = load_model(args.assets / "huginn", "musa")
    modules = [m for b in model.transformer.core_block for m in (b.attn.Wqkv, b.attn.proj, b.mlp.fc, b.mlp.proj)]
    with args.output.open("x", buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r, allow_nan=False) + "\n")
        emit(kind="setup", previous_sha256=digest(args.packed), panel_sha256=digest(args.panel),
             script_sha256=digest(Path(__file__)), protocol_sha256=digest(args.protocol),
             dependencies={p:digest(Path(__file__).with_name(p)) for p in ("packed_column_decode.py","packed_column_matvec.py","progressive_column_refresh.py")},
             revision=source[0]["revision"], wiki_revision=source[0]["wiki_revision"], torch=str(torch.__version__),
             card=torch.musa.get_device_name(), docs=earlier[0]["docs"])
        weights = []
        for i, module in enumerate(modules):
            ref = Refinement(module, str(i), nested_centers())
            weights.append(ref.banks["q4"])
            if i in (0, 2):
                mat = PackedMatrix(module)
                checks = same_columns(mat, ref)
                emit(kind="same_columns", index=i, checks=checks)
                del mat
            del ref
        arms = {"bf16_10":10, "bf16_12":12, "bf16_14":14, "expanded_q4_14":14, "expanded_q4_16":16,
                "record_16":16, "replay_16":16}
        with patch.dict(ARMS, {k:("native",v) for k,v in arms.items()}):
            for i, doc in enumerate(docs):
                normal = list(arms)[:5]
                for arm in (normal if i == 0 else list(reversed(normal))):
                    with ExitStack() as hooks:
                        if arm.startswith("expanded"):
                            for m, w in zip(modules, weights):
                                hooks.enter_context(patch.object(m, "forward", lambda x, weight=w: F.linear(x, weight)))
                        details, _ = decode_arm(model, [], arm, doc)
                    emit(kind="decode", **details)
                traces = [ProjectionTrace(m) for m in modules]
                outputs = []
                for arm in ("record_16", "replay_16"):
                    with ExitStack() as hooks:
                        for m, trace in zip(modules, traces):
                            func = trace.record if arm == "record_16" else trace.replay
                            hooks.enter_context(patch.object(m, "forward", func))
                        details, scores = decode_arm(model, [], arm, doc)
                    outputs.append((details, scores))
                    emit(kind="decode", **details)
                (record, a), (replay, b) = outputs
                correct = a.equal(b) and record["output_ids"] == replay["output_ids"]
                if not correct or any(t.index != 16 * 13 or t.index != len(t.values) for t in traces):
                    raise ValueError("oracle did not replay the recorded trajectory")
                emit(kind="verified", corpus=doc["corpus"], exact=correct, per_matrix=traces[0].index,
                     trace_bytes=sum(byte_count(x) for t in traces for x in t.values))
                del traces
                if torch.musa.max_memory_allocated() > 32 * 2**30:
                    raise MemoryError("card budget exceeded")
        emit(kind="complete", seconds=perf_counter()-start, peak=torch.musa.max_memory_allocated(),
             expanded_code_bytes=sum(byte_count(x) for x in weights))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "panel", "packed", "protocol", "output"):
        p.add_argument(arg, type=Path)
    main(p.parse_args())
