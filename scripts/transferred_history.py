"""Fit third-loop cache maps on one book and time independent, causal requests on two others."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import recurrent_prefill
from core_depth_report import read
from huginn_runtime import sync
from layer_history import REV, digest
from observable_history import basis, gram, prompt_moments
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_transport import projected_pair
from recurrent_prefill import SharedPromptBank, quality, run_request
from request_budget import fused


CUT = 6
RANK = 32
STRIDE = 4
LAYERS = range(CUT + 1, 24)
MODES = ("ordinary", "visible")
ARMS = ("native", "three", "cut6", "ideal", "boundary", *MODES)
native_build = recurrent_prefill.build


def ridge_factor(gram_matrix):
    matrix = gram_matrix.cpu().float()
    diag = matrix.diagonal(dim1=-2, dim2=-1)
    diag.add_(.01 * diag.mean(-1, keepdim=True).clamp_min(1e-8))
    return torch.linalg.cholesky(matrix)


class BoundaryDesign:
    """Reuse the same calibrated inverse for all layer and component targets."""

    def __init__(self, inputs):
        raw = inputs.float()
        self.center = raw.mean(0)
        self.scale = (raw - self.center).square().mean(0).clamp_min(1e-8).rsqrt()
        normalized = ((raw - self.center) * self.scale).cpu()
        factor = ridge_factor(normalized.T @ normalized)
        self.inverse = torch.cholesky_solve(normalized.T.contiguous(), factor).to(inputs.device, inputs.dtype)
        self.inputs = inputs

    def fit(self, y):
        mean = y.float().mean(0)
        standardized = self.inverse @ (y.float() - mean).to(self.inputs.dtype)
        weight = (standardized.float() * self.scale[:, None]).to(self.inputs.dtype)
        bias = mean - self.center @ weight.float()
        return weight, bias


def local_fit(x, residual):
    """Fit all heads simultaneously. Fold centering and scaling into the runtime map."""
    raw = x.float()
    center = raw.mean(1, keepdim=True)
    scale = (raw - center).square().mean(1, keepdim=True).clamp_min(1e-8).rsqrt()
    normalized = (raw - center) * scale
    mean = residual.mean(1, keepdim=True)
    factor = ridge_factor(gram(normalized))
    cross = normalized.transpose(1, 2) @ (residual - mean)
    weights = torch.cholesky_solve(cross.cpu(), factor).to(x.device)
    weights = (weights * scale.transpose(1, 2)).to(x.dtype)
    return weights, mean - center @ weights.float()


def source_trace(model, source, ids):
    n = len(ids)
    positions = torch.linspace(n - 2048, n - 2, 128, device=ids.device).round().long()
    queries, hidden = {}, {}
    count = 0

    def attention(module, q, k, v, mask, scaling, **kwargs):
        nonlocal count
        depth, layer = divmod(count, 24)
        count += 1
        if depth == 1:
            queries[layer] = q[0, :, positions].contiguous()
        return fused(module, q, k, v, mask, scaling, **kwargs)

    def capture(layer):
        visits = 0
        def before(module, inputs):
            nonlocal visits
            visits += 1
            if visits == 3:
                hidden[layer] = inputs[0][0, :n-1:STRIDE].contiguous()
        return before

    handles = [model.model.layers[l].register_forward_pre_hook(capture(l)) for l in range(CUT, 24)]
    try:
        with patch.object(recurrent_prefill, "fused", attention):
            bank, _ = native_build(model, source, ids, n + 1, "three")
    finally:
        for handle in handles:
            handle.remove()
    if count != 72 or len(hidden) != 24 - CUT or len(queries) != 24:
        raise ValueError("incomplete source prompt trace")
    return bank, positions, queries, hidden


def disjoint_books(args, tok):
    books = list(source_ids(args, tok, count=3))
    if len(books) != 3 or books[-1][0] != "test/2544.txt" or len({b[0] for b in books}) != 3:
        raise ValueError("calibration and evaluation documents must be disjoint")
    return books[-1], books[:2]


class FittedMaps:
    def __init__(self, model, source, ids):
        bank, positions, q, hidden = source_trace(model, source, ids)
        end = len(ids) - 1
        fit = slice(0, end, STRIDE)
        design = BoundaryDesign(hidden[CUT])
        self.boundary = {}
        self.bases = {}
        self.regression = {}
        self.statistics = []
        for l in LAYERS:
            self.boundary[l] = design.fit(hidden[l])
            shallow = [v[0, :, :end] for v in bank.buffers[24 + l]]
            delta = [y[0, :, :end].float() - x.float() for x, y in zip(shallow, bank.buffers[48+l], strict=True)]
            means = [d.mean(1, keepdim=True) for d in delta]
            centered = [d - m for d, m in zip(delta, means, strict=True)]
            query, weight, response = prompt_moments(q[l], shallow[0], positions, centered[1])
            output = model.model.layers[l].self_attn.o_proj.weight.float().reshape(-1, 16, 128).transpose(0, 1)
            visible = (basis(gram(centered[0], weight), gram(query)), basis(gram(response), gram(output)))
            for c in range(2):
                methods = (basis(gram(centered[c])), visible[c])
                targets = []
                for mode, (analysis, synthesis, energy) in zip(MODES, methods, strict=True):
                    self.bases[l, c, mode] = means[c], analysis, synthesis
                    targets.append(centered[c][:, fit] @ analysis)
                    self.statistics.append(dict(layer=l, component=c, mode=mode, retained=energy[RANK]))
                # Both bases get the same global features and head-local regression.
                target = torch.cat(targets, -1)
                rows, heads = len(design.inputs), target.shape[0]
                y = target.transpose(0, 1).reshape(rows, -1)
                global_w, global_b = design.fit(y)
                residual = y - ((design.inputs @ global_w).float() + global_b)
                local = torch.cat([bank.buffers[24*d+l][c][0, :, fit] for d in (0, 1)], -1)
                local_w, local_b = local_fit(local, residual.reshape(rows, heads, -1).transpose(0, 1))
                weights = global_w.reshape(global_w.shape[0], heads, -1)
                bias = global_b.reshape(heads, 1, -1) + local_b
                for j, mode in enumerate(MODES):
                    cols = slice(j * RANK, (j + 1) * RANK)
                    self.regression[l, c, mode] = (
                        weights[:, :, cols].reshape(global_w.shape[0], -1).contiguous(),
                        local_w[:, :128, cols].contiguous(), local_w[:, 128:, cols].contiguous(),
                        bias[:, :, cols].contiguous())

    def ideal(self, bank):
        n = bank.prefix - 1
        for l in LAYERS:
            for c in (0, 1):
                base = bank.buffers[24+l][c][0, :, :n].float()
                destination = bank.buffers[48+l][c][0, :, :n]
                mean, a, b = self.bases[l, c, "visible"]
                projection = ((destination.float() - base - mean) @ a) @ b
                destination.copy_(base + mean + projection)

    def component(self, bank, h, l, c, mode):
        n = bank.prefix
        first = bank.buffers[l][c][0, :, :n]
        second = bank.buffers[24+l][c][0, :, :n]
        wg, w1, w2, bias = self.regression[l, c, mode]
        mean, _, synthesis = self.bases[l, c, mode]
        coord = (h @ wg).reshape(n, first.shape[0], RANK).transpose(0, 1).float()
        coord += (first @ w1).float()
        coord += (second @ w2).float()
        return (second.float() + mean + ((coord + bias).bfloat16() @ synthesis.bfloat16()).float()).bfloat16()[None]

    def build(self, model, source, ids, capacity, arm):
        if arm in ("native", "three"):
            return native_build(model, source, ids, capacity, arm)
        if arm == "ideal":
            bank, _ = native_build(model, source, ids, capacity, "three")
            self.ideal(bank)
            return bank, None
        if arm not in ("cut6", "boundary", *MODES):
            raise ValueError("unknown fill")
        sources = [(0, 1, 1, 1) if arm == "cut6" and l > CUT else (0, 1, 2, 2) for l in range(24)]
        bank = SharedPromptBank(len(ids), capacity, sources)
        calls = 0
        def capture(module, q, k, v, mask, scaling, **kwargs):
            nonlocal calls
            depth, layer = divmod(calls, 24)
            if layer != module.layer_idx:
                raise ValueError("unexpected causal order")
            calls += 1
            bank.store(depth, layer, k, v)
            return fused(module, q, k, v, mask, scaling, **kwargs)
        with patch.object(model.model, "total_ut_steps", 2), patch.object(source, "eager_attention_forward", capture):
            _, states, _ = model.model(input_ids=ids[None], attention_mask={"full_attention": None}, use_cache=False)
            h = states[-1]
            del states
            at = torch.arange(len(ids), device=ids.device)
            rotary = model.model.rotary_emb(h, at[None])
            for l in range(CUT):
                h = model.model.layers[l](h, attention_mask=None, position_ids=at[None], cache_position=at,
                                          position_embeddings=rotary, current_ut=2)
        if calls != 48 + CUT:
            raise ValueError("incorrect paid attention count")
        bank.store(2, CUT, *projected_pair(model.model.layers[CUT], h, rotary, source))
        if arm == "boundary":
            for l in LAYERS:
                weight, bias = self.boundary[l]
                prediction = ((h @ weight).float() + bias).bfloat16()
                bank.store(2, l, *projected_pair(model.model.layers[l], prediction, rotary, source))
        elif arm in MODES:
            for l in LAYERS:
                bank.store(2, l, *(self.component(bank, h[0], l, c, arm) for c in (0, 1)))
        if any(pair is None for pair in bank.buffers):
            raise ValueError("incomplete deployed cache")
        return bank, None


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    base = read(args.reference)
    original = {(r["i"], r["arm"]): r for r in base if r["kind"] == "arm"}
    docs = {r["name"]: r for r in base if r["kind"] == "document"}
    if base[0]["revision"] != REV:
        raise ValueError("different reference checkpoint")
    model, tok, source = load_ouro(args.ouro, args.device)
    train, books = disjoint_books(args, tok)
    prefix = base[0]["prefix"]
    with args.output.open("x", buffering=1) as out:
        def write(**record):
            out.write(json.dumps(record, allow_nan=False) + "\n")
        write(kind="setup", revision=REV, torch=str(torch.__version__), device=torch.musa.get_device_name(),
              prefix=prefix, rank=RANK, cut=CUT, stride=STRIDE, ridge=.01)
        train_ids = train[2][:prefix]
        write(kind="source", name=train[0], char_offset=train[1], prefix_sha256=digest(train_ids),
              positions=len(train_ids[:-1:STRIDE]))
        tick = perf_counter()
        maps = FittedMaps(model, source, train_ids.to(args.device))
        sync(args.device)
        elapsed = perf_counter() - tick
        write(kind="calibration", seconds=elapsed, stats=maps.statistics)
        print("calibration", round(elapsed, 2), flush=True)
        schedule = ARMS
        if elapsed > 80:
            schedule = ()
        for i, (name, offset, cpu) in enumerate(books):
            if not schedule:
                break
            doc = docs[name]
            if (offset, digest(cpu), cpu[prefix:].tolist()) != (doc["char_offset"], doc["token_sha256"], doc["labels"]):
                raise ValueError("different evaluation request")
            ids = cpu.to(args.device)
            write(kind="document", i=i, name=name, char_offset=offset, token_sha256=digest(cpu),
                  labels=doc["labels"], arms=schedule)
            tick = perf_counter()
            results = {}
            with patch.object(recurrent_prefill, "build", maps.build):
                for arm in schedule:
                    outputs, timing = run_request(model, source, ids, prefix, arm, args.device)
                    if arm == "native":
                        teacher = outputs
                    result = quality(outputs, teacher, cpu[prefix:])
                    results[arm] = result["kl"]
                    write(kind="arm", i=i, arm=arm, **timing, **result)
                    if arm in ("native", "three"):
                        expected = original[i, arm]
                        if abs(expected["kl"] - result["kl"]) > .001 or max(abs(a-b) for a,b in zip(
                                expected["nll"], result["nll"], strict=True)) > .02:
                            raise ValueError("unmatched native control")
                    print(i, arm, round(result["kl"], 5), round(result["nll_excess"], 4),
                          round(timing["total_s"], 3), flush=True)
            elapsed = perf_counter() - tick
            write(kind="document_complete", i=i, seconds=elapsed)
            if not i:
                omit = results["visible"] >= .035 and results["visible"] > .8 * min(results["ordinary"], results["boundary"])
                schedule = tuple(a for a in ARMS if a != "ordinary" or not omit) if elapsed <= 155 else ()
                write(kind="decision", second=schedule)
        write(kind="complete", seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("ouro", "texts", "panel", "reference", "output"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--device", default="musa")
    main(parser.parse_args())
