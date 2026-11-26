"""Separate future readout information from cross-layer row allocation at fixed cost."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import request_budget
from block_replacement import BLOCK, KEEP, LAYERS
from history_rows import install
from layer_history import REV, digest
from matched_blocks import causal_pairs, matched
from observable_history import decode_path
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from recurrent_prefill import quality


def prompt_mass(model, source, ids, capacity):
    n = len(ids)
    positions = torch.linspace(n-2048, n-2, 16, device=ids.device).round().long()
    columns = torch.arange(n, device=ids.device)
    original = request_budget.fused
    scores = []
    count = 0

    def observe(module, q, k, v, mask, scaling, **kwargs):
        nonlocal count
        depth, layer = divmod(count, 24)
        count += 1
        if depth == 1 and layer in LAYERS:
            logits = (q[0, :, positions].contiguous() @ k[0].transpose(1, 2)).float()*scaling
            logits.masked_fill_(columns>positions[:, None], -torch.inf)
            weights = (logits-logits.logsumexp(-1, keepdim=True)).exp()
            mass = weights.reshape(q.shape[1], len(positions), n//BLOCK, BLOCK).transpose(1, 2)
            scores.append(mass.sum(-1).mean((0, 2)))
        return original(module, q, k, v, mask, scaling, **kwargs)

    with patch.object(request_budget, "fused", observe):
        bank, _ = request_budget.prefill(model, source, ids, capacity, "musa_flash", 1)
    if count != 96 or len(scores) != len(LAYERS):
        raise ValueError("missing prompt readout samples")
    return bank, scores, positions.tolist()


class FutureMass:
    def __init__(self, bank):
        self.n = bank.prefix
        k = bank.buffers[0][0]
        self.weight = {l:k.new_zeros((k.shape[1], bank.capacity), dtype=torch.float32) for l in LAYERS}
        self.heads = torch.arange(k.shape[1], device=k.device)[:, None]
        self.visits = {l:0 for l in LAYERS}

    def observe(self, layer, q, k, ids, pos, scale):
        if layer not in self.weight:
            return
        weight = self.weight[layer]
        if ids is None:
            logits = ((q @ k.transpose(-1, -2))*scale)[0, :, 0].float()
            logits[:, pos+1:] = -torch.inf
            weight.add_(logits.softmax(-1))
        else:
            keys = k[0, self.heads, ids]
            logits = ((q[0] @ keys.transpose(1, 2))*scale)[:, 0].float()
            weight.scatter_add_(1, ids, logits.softmax(-1))
        self.visits[layer] += 1

    def scores(self):
        if set(self.visits.values()) != {128}:
            raise ValueError("missing future query or loop")
        out = []
        for layer in LAYERS:
            # The dense final prompt word is always recomputed independently.
            w = self.weight[layer][:, :self.n].clone()
            w[:, -1] = 0
            out.append(w.reshape(len(w), -1, BLOCK).sum(-1).mean(0)/self.visits[layer])
        return out


def allocations(visible, future):
    total = torch.zeros_like(visible[0])
    for row in visible:
        total.add_(row)
    ref = [0, *sorted((total[1:-1].topk(KEEP//BLOCK-2).indices+1).tolist()), len(total)-1]
    choices, report = {}, {}
    for signal, layers in (("visible", visible), ("future", future)):
        a = torch.stack(layers).float().cpu().numpy().astype(np.float64)
        for mode, bands in (("global", [a.sum(0)]), ("bands", [part.sum(0) for part in np.split(a, 3)])):
            name = signal+"_"+mode
            selected, bounds = [], []
            for s in bands:
                rows, dual = matched(s, ref)
                if name == "visible_global":
                    rows = ref
                    dual["interior_mass"] = float(s[ref[1:-1]].sum())
                selected.append(rows)
                bounds.append(dual)
            if mode == "global":
                selected = selected*3
            if any(len(x)!=KEEP//BLOCK or causal_pairs(x, BLOCK)!=causal_pairs(ref, BLOCK) for x in selected):
                raise ValueError("unmatched row or attention work")
            choices[name] = selected
            report[name] = dict(blocks=selected, bounds=bounds,
                                common_to_next=[len(set(x)&set(y)) for x,y in zip(selected, selected[1:])],
                                common_to_reference=[len(set(x)&set(ref)) for x in selected])
    return choices, report, causal_pairs(ref, BLOCK)


def install_bands(bank, exact, bands, device):
    end = bank.prefix-1
    masks = []
    for blocks in bands:
        mask = torch.zeros(bank.prefix//BLOCK, device=device, dtype=torch.bool)
        mask[blocks] = True
        masks.append(mask.repeat_interleave(BLOCK)[:end][None, None, :, None])
    for layer in range(24):
        for c in (0, 1):
            base = bank.buffers[24+layer][c][:, :, :end]
            dst = bank.buffers[48+layer][c][:, :, :end]
            torch.where(masks[layer//8], exact[layer][c].to(device), base, out=dst)
            bank.buffers[72+layer][c][:, :, :end].copy_(dst)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    if json.loads(args.model_manifest.read_text())["revision"] != REV:
        raise ValueError("different model revision")
    n = 32704
    model, tok, source = load_ouro(args.ouro, args.device)
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        emit(kind="setup", revision=REV, torch=str(torch.__version__), device=torch.musa.get_device_name(),
             prefix=n, block=BLOCK, keep=KEEP, layers=LAYERS, prompt_queries=16, band_width=8)
        for i, (name, offset, cpu) in enumerate(source_ids(args, tok)):
            tick = perf_counter()
            ids = cpu.to(args.device)
            emit(kind="document", i=i, name=name, char_offset=offset, token_sha256=digest(cpu), labels=cpu[n:].tolist())
            bank, visible, positions = prompt_mass(model, source, ids[:n], len(ids))
            future = FutureMass(bank)
            teacher = decode_path(model, source, bank, ids, args.device, future)
            emit(kind="arm", i=i, arm="native", **quality(teacher, teacher, cpu[n:]))
            fs = future.scores()
            choices, audit, pairs = allocations(visible, fs)
            emit(kind="addresses", i=i, selectors=audit, pairs_per_layer=pairs, positions=positions,
                 visible_scores=[x.tolist() for x in visible], future_scores=[x.tolist() for x in fs])
            exact = [[x[:, :, :n-1].cpu() for x in kv] for kv in bank.buffers[48:72]]
            for arm in ("three", "two", *choices):
                if arm in choices:
                    install_bands(bank, exact, choices[arm], args.device)
                else:
                    install(bank, None, arm, None, args.device)
                outputs = decode_path(model, source, bank, ids, args.device)
                metric = quality(outputs, teacher, cpu[n:])
                emit(kind="arm", i=i, arm=arm, **metric)
                print(name, arm, round(metric["kl"], 5), round(metric["nll_excess"], 4), flush=True)
            del bank, exact, future
            torch.musa.empty_cache()
            duration = perf_counter()-tick
            emit(kind="document_complete", i=i, seconds=duration)
            if not i and duration > 106:
                break
        emit(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "model_manifest", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
