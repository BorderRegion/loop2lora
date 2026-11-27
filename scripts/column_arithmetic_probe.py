"""Separate state, selection, packed decoding and reduction for a single physical projection."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from huginn_runtime import load_model
from logit_direction import digest
from packed_column_decode import relative
from packed_column_matvec import PackedMatrix
from progressive_column_refresh import Refinement, nested_centers


@torch.inference_mode()
def main(args):
    start = perf_counter()
    model, _ = load_model(args.assets / "huginn", "musa")
    module = model.transformer.core_block[0].mlp.fc
    ref = Refinement(module, "gate_value", nested_centers())
    mat = PackedMatrix(module)
    torch.musa.manual_seed(17302)
    base = torch.randn((1, 1, mat.n), device="musa")
    xs = [(base + .3 * torch.randn_like(base)).bfloat16() for _ in range(3)]
    coarse, fine, difference = (ref.banks[n] for n in ("coarse", "q4", "residual"))
    def parts():
        return [a[:, :mat.m].float().sum(0).view(1, 1, -1) for a in (mat.partial, mat.extra)]
    mat.mode = "event"
    first = mat(xs[0])
    a0, b0 = parts()
    cf, ff = F.linear(xs[0], coarse), F.linear(xs[0], fine)
    r0 = ff.float() - cf.float()
    original_r = mat.residual.clone()
    mask_dx = mat.select(xs[1])
    mask = mat.mask.clone()
    inactive_zero = mask_dx.masked_fill(~mask, 0).view_as(xs[1])
    native_c = F.linear(xs[1], coarse)
    native_d = F.linear(inactive_zero, difference)
    wanted = (native_c.float() + r0 + native_d.float()).bfloat16()
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, allow_nan=False) + "\n")
        emit(kind="setup", budget_sha256=digest(args.budget), protocol_sha256=digest(args.protocol),
             script_sha256=digest(Path(__file__)), dependencies=[digest(Path(__file__).with_name(s)) for s in
                 ("packed_column_matvec.py","progressive_column_refresh.py")], revision=json.loads(args.budget.read_text().splitlines()[0])["revision"],
             card=torch.musa.get_device_name(), torch=str(torch.__version__))
        emit(kind="first", coarse=relative(a0.bfloat16(), cf), fine=relative(b0.bfloat16(), ff),
             output=relative(first, ff), state=relative(original_r, r0.view(-1)), selected=int(mask.sum()))
        for label, dx, selector in (("masked",mask_dx,mask), ("masked_repeat",mask_dx,mask),
                                    ("prezero",inactive_zero,mask), ("all_on_prezero",inactive_zero,torch.ones_like(mask))):
            mat.residual.copy_(original_r)
            output = mat.multiply(xs[1], dx, selector, 2)
            a, b = parts()
            packed_r = mat.residual.view_as(wanted)
            recomposed = (a.bfloat16().float() + original_r.view_as(a) + b.bfloat16().float()).bfloat16()
            worst = (output.float() - wanted.float()).abs().view(-1).topk(4).indices
            indices = worst.tolist()
            def sample(scores):
                return scores.flatten()[worst].float().tolist()
            # For these rows, reconstruct the actual physical plane bytes on CPU.
            cols = torch.arange(mat.n)
            ref_rows = []
            for row in indices:
                tile, inside = divmod(row, 128)
                shift = (inside % 4) * 2
                hi = (mat.high[tile, :, inside // 4].cpu().long() >> shift) & 3
                lo = (mat.low[tile, :, inside // 4].cpu().long() >> shift) & 3
                scale = mat.scales[tile, :, inside].cpu().float()[cols // 128]
                c = (mat.coarse.cpu()[hi] * scale).bfloat16().float()
                f = (mat.fine.cpu()[hi * 4 + lo] * scale).bfloat16().float()
                d = (f - c).bfloat16().float()
                ref_rows.append(dict(row=row, packed_vs_dense_c=relative(c, coarse[row].cpu()),
                                     packed_vs_dense_d=relative(d, difference[row].cpu()),
                                     host_base=float(c @ xs[1].cpu().flatten().float()),
                                     host_update=float(d @ inactive_zero.cpu().flatten().float())))
            emit(kind="path", mode=label, coarse=relative(a.bfloat16(),native_c), delta=relative(b.bfloat16(),native_d),
                 output=relative(output,wanted), merge=relative(output,recomposed),
                 cumulative=relative(packed_r,r0+native_d.float()),
                 worst=indices, kernel_a=sample(a), native_a=sample(native_c), kernel_b=sample(b), native_b=sample(native_d),
                 host_rows=ref_rows)
        emit(kind="complete", peak=torch.musa.max_memory_allocated(), seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for param in ("assets", "budget", "protocol", "output"):
        p.add_argument(param, type=Path)
    main(p.parse_args())
