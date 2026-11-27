"""Single-vector products using packed ordinary four-bit or selectively read split codes."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from progressive_column_refresh import nested_centers
from weight_span import GROUP, normal_codebook


ROWS = 128


@triton.jit
def _products(upper, lower, scales, fine, coarse, x, dx, selected, partial, extra,
              n, padded_m, groups, MODE: tl.constexpr, R: tl.constexpr, K: tl.constexpr):
    # One group has a distinct scale for each physical output row.
    tile = tl.program_id(0)
    group = tl.program_id(1)
    row = tl.arange(0, R)
    scale = tl.load(scales + (tile * groups + group) * R + row).to(tl.float32)
    a = tl.full((R,), 0, tl.float32)
    b = tl.full((R,), 0, tl.float32)
    for section in tl.static_range(128 // K):
        col = group * 128 + section * K + tl.arange(0, K)
        valid = col < n
        v = tl.load(x + col, valid, 0).to(tl.float32)
        if MODE == 0:
            index = (tile * n + col[:, None]) * (R // 2) + row[None, :] // 2
            packed = tl.load(upper + index, valid[:, None], 0).to(tl.int32)
            code = (packed >> (4 * (row[None, :] % 2))) & 15
            w = (tl.load(fine + code) * scale[None, :]).to(tl.bfloat16).to(tl.float32)
            a += tl.sum(w * v[:, None], 0)
        else:
            index = (tile * n + col[:, None]) * (R // 4) + row[None, :] // 4
            shift = 2 * (row[None, :] % 4)
            hi = (tl.load(upper + index, valid[:, None], 0).to(tl.int32) >> shift) & 3
            c = (tl.load(coarse + hi) * scale[None, :]).to(tl.bfloat16).to(tl.float32)
            a += tl.sum(c * v[:, None], 0)
            if MODE == 1:
                use = valid
                d = v
            else:
                use = valid & tl.load(selected + col, valid, 0).to(tl.int1)
                d = tl.load(dx + col, use, 0).to(tl.float32)
            lo = (tl.load(lower + index, use[:, None], 0).to(tl.int32) >> shift) & 3
            w = (tl.load(fine + hi * 4 + lo) * scale[None, :]).to(tl.bfloat16).to(tl.float32)
            if MODE == 2:
                w = (w - c).to(tl.bfloat16).to(tl.float32)
            b += tl.sum(w * d[:, None], 0)
    out_index = group * padded_m + tile * R + row
    tl.store(partial + out_index, a)
    if MODE != 0:
        tl.store(extra + out_index, b)


@triton.jit
def _finish(partial, extra, previous, updated, out, m, padded_m, groups,
            G: tl.constexpr, R: tl.constexpr, MODE: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    group = tl.arange(0, G)
    index = group[:, None] * padded_m + row[None, :]
    valid = (group[:, None] < groups) & (row[None, :] < m)
    base = tl.sum(tl.load(partial + index, valid, 0), 0).to(tl.bfloat16).to(tl.float32)
    if MODE == 0:
        result = base
    else:
        add = tl.sum(tl.load(extra + index, valid, 0), 0).to(tl.bfloat16).to(tl.float32)
        if MODE == 1:
            r = add - base
            result = add
        else:
            r = tl.load(previous + row, row < m, 0) + add
            result = base + r
        tl.store(updated + row, r, row < m)
    tl.store(out + row, result, row < m)


def pack_rows(code, bits):
    """Pack adjacent output rows into the same byte; input columns are outermost."""
    width = 8 // bits
    rows = code.T.contiguous().reshape(code.shape[1], -1, width)
    packed = rows[:, :, 0].clone()
    for j in range(1, width):
        packed.bitwise_or_(rows[:, :, j] << (bits * j))
    return packed


class PackedMatrix:
    def __init__(self, module):
        self.module = module
        self.m, self.n = module.weight.shape
        self.groups = triton.cdiv(self.n, GROUP)
        tiles = triton.cdiv(self.m, ROWS)
        self.padded_m = tiles * ROWS
        dev = module.weight.device
        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=dev)
        self.packed = empty((tiles, self.n, ROWS // 2), torch.uint8)
        self.high = empty((tiles, self.n, ROWS // 4), torch.uint8)
        self.low = torch.empty_like(self.high)
        self.scales = empty((tiles, self.groups, ROWS), torch.float16)
        positive = torch.tensor(normal_codebook(4), device=dev, dtype=torch.float32)
        self.fine = torch.cat((-positive.flip((0,)), positive))
        self.coarse = torch.tensor(nested_centers(), device=dev, dtype=torch.float32)
        edges = (positive[:-1] + positive[1:]) * .5
        norm2 = torch.zeros(self.n, device=dev, dtype=torch.float32)
        for i in range(tiles):
            start = i * ROWS
            weight = module.weight[start:start + ROWS]
            count = weight.shape[0]
            values = F.pad(weight.float(), (0, self.groups * GROUP - self.n, 0, ROWS - count))
            values = values.reshape(ROWS, self.groups, GROUP)
            square = values.square().sum(-1)
            square[:, :-1] /= GROUP
            square[:, -1] /= self.n - (self.groups - 1) * GROUP
            scale = square.sqrt().half()
            self.scales[i].copy_(scale.T)
            raw = values / scale.float().clamp_min(1e-12)[:, :, None]
            level = torch.bucketize(raw.abs(), edges, right=True)
            code = torch.where(raw < 0, 7 - level, 8 + level)
            def dense(book, indices):
                return (book[indices] * scale.float()[:, :, None]).reshape(ROWS, -1)[:count, :self.n].bfloat16()
            fine = dense(self.fine, code)
            coarse = dense(self.coarse, code >> 2)
            diff = (fine.float() - coarse.float()).bfloat16()
            norm2 += diff.float().square().sum(0)
            codes = code.reshape(ROWS, -1)[:, :self.n].to(torch.uint8)
            self.packed[i].copy_(pack_rows(codes, 4))
            self.high[i].copy_(pack_rows(codes >> 2, 2))
            self.low[i].copy_(pack_rows(codes & 3, 2))
        norm = norm2.sqrt()
        self.norm = (norm / norm.mean()).half()
        self.last = empty(self.n, torch.bfloat16)
        self.residual = empty(self.m, torch.float32)
        self.next_residual = torch.empty_like(self.residual)
        self.mask = empty(self.n, torch.bool)
        self.partial = empty((self.groups, self.padded_m), torch.float32)
        self.extra = torch.empty_like(self.partial)
        self.mode = "q4"
        self.first = True

    def multiply(self, x, dx, mask, mode):
        out = x.new_empty((*x.shape[:-1], self.m))
        _products[(self.padded_m // ROWS, self.groups)](
            self.packed if mode == 0 else self.high, self.low, self.scales, self.fine, self.coarse,
            x, dx, mask, self.partial, self.extra, self.n, self.padded_m, self.groups,
            MODE=mode, R=ROWS, K=32, num_warps=4)
        _finish[(triton.cdiv(self.m, 16),)](
            self.partial, self.extra, self.residual, self.next_residual, out, self.m, self.padded_m, self.groups,
            G=triton.next_power_of_2(self.groups), R=16, MODE=mode, num_warps=4)
        if mode != 0:
            self.residual, self.next_residual = self.next_residual, self.residual
        return out

    def select(self, x):
        flat = x.view(-1)
        delta = flat.float() - self.last.float()
        idx = (delta.abs() * self.norm.float()).topk(self.n // 4, sorted=False).indices
        self.mask.zero_().scatter_(0, idx, True)
        torch.where(self.mask, flat, self.last, out=self.last)
        return delta.bfloat16()

    def __call__(self, x):
        if x.numel() != self.n:
            raise ValueError("packed decoder expects one current token")
        x = x.contiguous()
        if self.mode == "q4":
            return self.multiply(x, x, self.mask, 0)
        if self.first:
            self.first = False
            self.last.copy_(x.view(-1))
            return self.multiply(x, x, self.mask, 1)
        return self.multiply(x, self.select(x), self.mask, 2)
