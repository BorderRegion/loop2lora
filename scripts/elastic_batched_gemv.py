"""Inspect public batched GEMV dispatch for shared and physically repeated weights."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from elastic_native_probe import huginn_rows, ouro_rows, timed
from elastic_projection_tiles import GraphKernels


def measure(cap, inspector, emit):
    for name, module in cap.modules.items():
        pairs = cap.projections[name]
        xs = [x for x, y in pairs]
        expected = [y for x, y in pairs]
        batch = torch.cat(xs)
        weight = module.weight
        assert weight.is_contiguous() and module.bias is None
        shared = weight[None].expand(len(xs), -1, -1)
        copies = shared.contiguous()
        assert shared.stride(0) == 0 and copies.stride(0) == weight.numel()

        def row(mat):
            return torch.bmm(batch, mat.transpose(1, 2)).split(1)

        def col(mat):
            return torch.bmm(mat, batch.transpose(1, 2)).transpose(1, 2).split(1)

        plans = dict(single=lambda: [module(x) for x in xs], wide=lambda: module(batch).split(1),
                     row_shared=lambda: row(shared), col_shared=lambda: col(shared),
                     row_copies=lambda: row(copies), col_copies=lambda: col(copies))
        signatures = {key: inspector.inspect(fn) for key,fn in plans.items()}
        result = timed(plans, expected, 7)
        emit(kind="bmm", name=name, elements_per_row=expected[0].numel(),
             weight_bytes=weight.numel()*weight.element_size(), copy_bytes=copies.numel()*copies.element_size(),
             signatures=signatures, **result)
        del plans, copies, shared


@torch.inference_mode()
def main(args):
    import torch_musa
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        before = perf_counter()
        probe = GraphKernels()
        emit(kind="setup", model=args.model, width=4, l2_bytes=probe.l2, torch=str(torch.__version__),
             torch_musa=str(torch_musa.__version__), device=torch.musa.get_device_name(0))
        model, cap, _ = huginn_rows(args,emit) if args.model == "huginn" else ouro_rows(args,emit)
        measure(cap, probe, emit)
        emit(kind="complete", elapsed_s=perf_counter()-before, peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("huginn","ouro"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", type=Path, default=Path("evidence/146/panel.jsonl"))
    parser.add_argument("--witnesses", type=Path, default=Path("evidence/147/witnesses.jsonl"))
    parser.set_defaults(extend_ouro_prompt=True)
    main(parser.parse_args())
