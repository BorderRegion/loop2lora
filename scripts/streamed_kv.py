"""Direct sparse attention on BF16 and residual-coded Ouro prefix caches."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from fused_packed_read import fused, unpack_component


ROWS = 32


@triton.jit
def _plane(base, code, scales, h, physical, coded, valid, channels, length, prefix,
           D: tl.constexpr, PACKED: tl.constexpr):
    if PACKED:
        value = unpack_component(base, code, scales, h, physical, coded, valid, channels, length, prefix, D)
        return value.to(tl.bfloat16).to(tl.float32)
    else:
        addr = (h * length + physical[:, None]) * D + channels[None, :]
        return tl.load(base + addr, mask=valid[:, None], other=0).to(tl.float32)


@triton.jit
def _split_read(base, code, scales, ids, query_or_prob, out, width, is_head, is_word,
                vector_head, vector_element, length, prefix, cut, offset, scaling,
                D: tl.constexpr, R: tl.constexpr, PACKED: tl.constexpr, VALUE: tl.constexpr):
    tile, h = tl.program_id(0), tl.program_id(1)
    rows = tile * R + tl.arange(0, R)
    ch = tl.arange(0, D)
    valid = rows < width
    words = tl.load(ids + h * is_head + rows * is_word, mask=valid, other=0).to(tl.int32)
    physical = words + tl.where(words >= cut, offset, 0)
    plane = _plane(base, code, scales, h, physical, tl.minimum(words, cut), valid, ch,
                   length, prefix, D, PACKED)
    if VALUE:
        prob = tl.load(query_or_prob + h * vector_head + rows * vector_element, mask=valid, other=0).to(tl.float32)
        subtotal = tl.sum(plane * prob[:, None], axis=0)
        tl.store(out + (h * tl.num_programs(0) + tile) * D + ch, subtotal)
    else:
        query = tl.load(query_or_prob + h * vector_head + ch * vector_element).to(tl.float32)
        dot = tl.sum(plane * query[None, :], axis=1).to(tl.bfloat16).to(tl.float32)
        scaled = (dot * scaling).to(tl.bfloat16).to(tl.float32)
        tl.store(out + h * width + rows, scaled, mask=valid)


@triton.jit
def _online_read(k, kc, ks, v, vc, vs, ids, q, partial, statistics, width,
                 is_head, is_word, q_head, q_channel, length, prefix, cut, offset, scaling,
                 D: tl.constexpr, R: tl.constexpr, PACKED: tl.constexpr):
    tile, h = tl.program_id(0), tl.program_id(1)
    rows = tile * R + tl.arange(0, R)
    ch = tl.arange(0, D)
    valid = rows < width
    words = tl.load(ids + h * is_head + rows * is_word, mask=valid, other=0).to(tl.int32)
    physical = words + tl.where(words >= cut, offset, 0)
    coded = tl.minimum(words, cut)
    keys = _plane(k, kc, ks, h, physical, coded, valid, ch, length, prefix, D, PACKED)
    query = tl.load(q + h * q_head + ch * q_channel).to(tl.float32)
    dot = tl.sum(query[None, :] * keys, axis=1).to(tl.bfloat16).to(tl.float32)
    score = tl.where(valid, (dot * scaling).to(tl.bfloat16).to(tl.float32), -float("inf"))
    peak = tl.max(score, axis=0)
    weight = tl.exp(score - peak)
    denom = tl.sum(weight, axis=0)
    values = _plane(v, vc, vs, h, physical, coded, valid, ch, length, prefix, D, PACKED)
    subtotal = tl.sum(weight[:, None] * values, axis=0)
    p = h * tl.num_programs(0) + tile
    tl.store(partial + p * D + ch, subtotal)
    tl.store(statistics + p * 2, peak)
    tl.store(statistics + p * 2 + 1, denom)


@triton.jit
def _merge(partial, statistics, out, tiles, D: tl.constexpr, SPLITS: tl.constexpr, CH: tl.constexpr):
    h = tl.program_id(1)
    channel = tl.program_id(0) * CH + tl.arange(0, CH)
    tile = tl.arange(0, SPLITS)
    valid = tile < tiles
    position = h * tiles + tile
    peak = tl.load(statistics + position * 2, mask=valid, other=-float("inf"))
    denom = tl.load(statistics + position * 2 + 1, mask=valid, other=0)
    weight = tl.exp(peak - tl.max(peak, axis=0))
    subtotal = tl.load(partial + position[:, None] * D + channel[None, :], mask=valid[:, None], other=0)
    result = tl.sum(subtotal * weight[:, None], axis=0) / tl.sum(denom * weight, axis=0)
    tl.store(out + h * D + channel, result)


def selected(bank, slot, ids, heads):
    if slot >= 48:
        return fused(bank, slot, ids)
    physical = ids + (ids >= bank.cut) * bank.offsets[slot] if bank.offsets[slot] else ids
    return tuple(x[0, heads, physical][None] for x in bank.buffers[slot])


def aggregate(q, k, v, scaling, method):
    if method == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=0., scale=scaling)
    score = ((q @ k.transpose(-1, -2)) * scaling).float()
    return score.softmax(-1).to(v.dtype) @ v


def streamed(bank, slot, ids, query, scaling, method):
    k, v = bank.buffers[slot]
    h, width = ids.shape
    d, length = k.shape[-1], k.shape[2]
    if d != 128 or query.shape != (1, h, 1, d) or k.dtype != torch.bfloat16 or not width:
        raise ValueError("unexpected sparse decoder shape")
    packed = slot >= 48
    (kc, ks), (vc, vs) = bank.residuals[slot % 24] if packed else ((k, k), (v, v))
    tiles = triton.cdiv(width, ROWS)
    partial = torch.empty((h, tiles, d), device=query.device, dtype=torch.float32)
    common = (length, bank.prefix, bank.cut, bank.offsets[slot], scaling)
    grid = (tiles, h)
    if method == "split":
        scores = partial.new_empty((h, width))
        _split_read[grid](k, kc, ks, ids, query, scores, width, *ids.stride(), query.stride(1), query.stride(-1),
                          *common, D=d, R=ROWS, PACKED=packed, VALUE=False, num_warps=4)
        p = scores.softmax(-1).to(k.dtype)
        _split_read[grid](v, vc, vs, ids, p, partial, width, *ids.stride(), *p.stride(), *common,
                          D=d, R=ROWS, PACKED=packed, VALUE=True, num_warps=4)
        return partial.sum(1).to(k.dtype)[None, :, None, :]
    if method != "online":
        raise ValueError(f"unknown direct reader {method}")
    statistics = partial.new_empty((h, tiles, 2))
    out = query.new_empty((1, h, 1, d))
    _online_read[grid](k, kc, ks, v, vc, vs, ids, query, partial, statistics, width, *ids.stride(),
                       query.stride(1), query.stride(-1), *common, D=d, R=ROWS, PACKED=packed, num_warps=4)
    _merge[(d // 16, h)](partial, statistics, out, tiles, D=d, SPLITS=triton.next_power_of_2(tiles), CH=16, num_warps=4)
    return out
