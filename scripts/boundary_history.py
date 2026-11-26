"""Test single-boundary prompt KV prediction and causal deep-neighbor residuals."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from block_history import DropRows
from core_depth_report import read
from history_rows import install
from huginn_runtime import sync
from layer_history import REV, digest
from natural_decode import run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt, reader_for
from recurrent_prefill import quality
from request_budget import prefill
from unrefined_history import last_with


ARMS = ("native", "three", "early_drop", "donor", "early_map", "early_residual", "early_h1", "end_map")


class EarlyDrop(DropRows):
    def __init__(self, base, bank, arm, dense=False):
        super().__init__(base, bank, "sample_only", dense)

    def outside_positions(self, ids):
        depth, layer = divmod(self.count - 1, 24)
        if depth == 1 and layer <= 6:
            return torch.zeros_like(ids, dtype=torch.bool)
        return super().outside_positions(ids)


def boundaries(model, source, ids, capacity):
    found = {}
    visits = 0

    def save_end(module, args, output):
        if "end" not in found:
            found["end"] = output[0].detach()

    def save_early(module, args):
        nonlocal visits
        visits += 1
        if visits == 2:
            found["early"] = args[0][0].detach()

    hooks = (model.model.norm.register_forward_hook(save_end),
             model.model.layers[6].register_forward_pre_hook(save_early))
    try:
        bank, _ = prefill(model, source, ids, capacity, "musa_flash", 1)
    finally:
        for handle in hooks:
            handle.remove()
    if visits != 4 or len(found) != 2 or any(h.shape != (len(ids), 2048) for h in found.values()):
        raise ValueError("incorrect boundary capture")
    return bank, found


class PromptRows:
    def __init__(self, bank, model, source, device):
        self.bank = bank
        self.rotate_half = source.rotate_half
        pos = torch.arange(bank.prefix, device=device)
        cut = bank.prefix - (bank.prefix // 4 - 16)
        remote = (pos >= 16) & (pos < cut)
        self.missing = pos[remote & (pos % 8 != 7)]
        self.donor = pos[(pos < 16) | (remote & (pos % 8 == 7))]
        recent = (pos >= cut) & (pos < bank.prefix - 1)
        held = (pos - cut) % 16 == 0
        self.fit = pos[recent & ~held]
        self.valid = pos[recent & held]
        cos, sin = model.model.rotary_emb(bank.buffers[0][0], pos[None])
        self.cos, self.sin = cos[0, :, None].float(), sin[0, :, None].float()
        self.square = self.cos.square() + self.sin.square()
        if float(self.square.min()) < .5:
            raise ValueError("invalid rotary geometry")

    def read(self, depth, layer, component, ix):
        x = self.bank.buffers[24 * depth + layer][component][0].index_select(1, ix).transpose(0, 1)
        if component == 0:
            x = x.float()
            x = (x * self.cos[ix] - self.rotate_half(x) * self.sin[ix]) / self.square[ix]
        return x.reshape(len(ix), -1).float()

    def write(self, depth, layer, component, result):
        x = result.reshape(len(self.missing), 16, 128)
        if component == 0:
            x = x * self.cos[self.missing] + self.rotate_half(x) * self.sin[self.missing]
        native = x.transpose(0, 1).bfloat16().contiguous()
        self.bank.buffers[24 * depth + layer][component][0].index_copy_(1, self.missing, native)
        if depth == 2:
            self.bank.buffers[72 + layer][component][0].index_copy_(1, self.missing, native)


class GlobalMap:
    def __init__(self, boundary, rows, early):
        x = boundary.float()
        x *= x.square().mean(-1, keepdim=True).clamp_min(1e-10).rsqrt()
        calibration = x[rows.fit]
        center = calibration.mean(0)
        scale = (calibration - center).square().mean(0).clamp_min(1e-8).rsqrt()
        self.x = ((x - center) * scale).bfloat16()
        fit = self.x[rows.fit].float().cpu()
        gram = fit.T @ fit
        diag = gram.diagonal()
        diag.add_(.01 * diag.mean())
        factor = torch.linalg.cholesky(gram)
        projector = torch.cholesky_solve(fit.T.contiguous(), factor).to(boundary.device, torch.bfloat16)
        self.maps = {}
        for depth in (1, 2):
            for layer in range(24):
                if early and depth == 1 and layer <= 6:
                    continue
                for component in (0, 1):
                    key = (depth, layer, component)
                    target = rows.read(*key, rows.fit)
                    mean = target.mean(0)
                    self.maps[key] = (projector @ (target - mean).bfloat16(), mean)

    def predict(self, key, ix):
        weight, mean = self.maps[key]
        return (self.x[ix] @ weight).float() + mean


class DonorLookup:
    def __init__(self, boundary, ids, rows):
        query = torch.cat((rows.missing, rows.valid))
        norm = F.normalize(boundary.float(), dim=-1).bfloat16()
        table = norm[rows.donor].T.contiguous()
        ids_at_donor = ids[rows.donor]
        self.indices, self.weights = [], []
        matches = []
        for pos in query.split(1024):
            scores = (norm[pos] @ table).float()
            past = rows.donor[None] < pos[:, None]
            same = (ids[pos, None] == ids_at_donor) & past
            any_same = same.any(1, keepdim=True)
            valid = torch.where(any_same, same, past)
            values, indices = scores.masked_fill(~valid, -torch.inf).topk(4, dim=1)
            self.indices.append(indices)
            self.weights.append((values / .1).softmax(1))
            matches.append(any_same)
        self.indices = torch.cat(self.indices)
        self.weights = torch.cat(self.weights)
        active = self.weights > 0
        if not torch.all((rows.donor[self.indices] < query[:, None]) | ~active) or not torch.isfinite(self.weights).all():
            raise ValueError("unavailable donor")
        self.same_fraction = float(torch.cat(matches)[:len(rows.missing)].float().mean())

    def average(self, values, area):
        indices, weights = self.indices[area], self.weights[area]
        out = torch.zeros(len(indices), values.shape[1], device=values.device)
        for j in range(indices.shape[1]):
            out.addcmul_(values[indices[:, j]], weights[:, j:j+1])
        return out


def install_estimate(arm, rows, mapping, lookup):
    beta_means = []
    split = len(rows.missing)
    for depth in (1, 2):
        for layer in range(24):
            initial = depth == 1 and layer <= 6
            # end_map follows early_h1, which already wrote every other slot with the same map.
            if initial != (arm == "end_map"):
                continue
            for c in (0, 1):
                key = (depth, layer, c)
                if arm == "donor":
                    pred = lookup.average(rows.read(*key, rows.donor), slice(0, split))
                else:
                    pred = mapping.predict(key, rows.missing)
                    if arm == "early_residual":
                        errors = rows.read(*key, rows.donor) - mapping.predict(key, rows.donor)
                        validation = rows.read(*key, rows.valid) - mapping.predict(key, rows.valid)
                        estimate = lookup.average(errors, slice(split, None)).view(-1, 16, 128)
                        beta = ((estimate * validation.view_as(estimate)).sum((0, 2))
                                / estimate.square().sum((0, 2)).clamp_min(1e-10)).clamp(0, 1)
                        beta_means.append(beta.mean())
                        adjustment = lookup.average(errors, slice(0, split))
                        pred.view(-1, 16, 128).addcmul_(adjustment.view(-1, 16, 128), beta[None, :, None])
                rows.write(*key, pred)
    return float(torch.stack(beta_means).mean()) if beta_means else None


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    ref = read(args.reference)
    if ref[0]["revision"] != REV:
        raise ValueError("different model revision")
    docs = {r["name"]: r for r in ref if r["kind"] == "document"}
    ground = {(r["i"], r["arm"]): r for r in ref if r["kind"] == "arm"}
    model, tok, source = load_ouro(args.ouro, args.device)
    n = ref[0]["prefix"]
    arms = list(ARMS)
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")

        write(kind="setup", revision=REV, torch=str(torch.__version__), prefix=n, device=torch.musa.get_device_name())
        for i, (name, offset, cpu) in enumerate(source_ids(args, tok)):
            tick = perf_counter()
            doc = docs[name]
            if (offset, digest(cpu), cpu[n:].tolist()) != (doc["char_offset"], doc["token_sha256"], doc["labels"]):
                raise ValueError("changed calibration prompt or continuation")
            ids = cpu.to(args.device)
            write(kind="document", i=i, name=name, char_offset=offset, token_sha256=digest(cpu),
                  labels=doc["labels"], arms=arms)
            bank, boundary = boundaries(model, source, ids[:n], len(ids))
            rows = PromptRows(bank, model, source, args.device)
            write(kind="layout", i=i, missing=len(rows.missing), donors=len(rows.donor), fit=len(rows.fit),
                  validation=len(rows.valid))
            lookup = None
            maps, metrics = {}, {}
            for arm in arms:
                if arm == "three":
                    install(bank, None, "three", None, args.device)
                if arm in ("donor", "early_residual") and lookup is None:
                    sync(args.device)
                    build = perf_counter()
                    lookup = DonorLookup(boundary["early"], ids[:n], rows)
                    sync(args.device)
                    write(kind="directory", i=i, seconds=perf_counter()-build, same_id=lookup.same_fraction)
                if arm in ("early_map", "early_residual", "early_h1", "end_map"):
                    key = "end" if arm in ("early_h1", "end_map") else "early"
                    if key not in maps:
                        sync(args.device)
                        build = perf_counter()
                        maps[key] = GlobalMap(boundary[key], rows, key == "early")
                        sync(args.device)
                        write(kind="fit", i=i, source=key, seconds=perf_counter()-build, matrices=len(maps[key].maps))
                if arm in ("donor", "early_map", "early_residual", "early_h1", "end_map"):
                    sync(args.device)
                    build = perf_counter()
                    beta = install_estimate(arm, rows, None if arm == "donor" else maps[key], lookup)
                    sync(args.device)
                    write(kind="write", i=i, arm=arm, seconds=perf_counter()-build, mean_beta=beta)
                if arm == "early_drop":
                    first = last_with(model, source, bank, ids, arm, EarlyDrop)
                else:
                    first = last_prompt(model, source, bank, ids)
                core = reader_for(bank, model, args.device)
                reader = EarlyDrop(core, bank, arm) if arm == "early_drop" else core
                suffix, _ = run_arm(model, source, bank, ids, n, "shared4096", args.device, reader)
                outputs = torch.cat((first[None], suffix))
                if arm == "native":
                    teacher = outputs
                metric = quality(outputs, teacher, cpu[n:])
                metrics[arm] = metric
                write(kind="arm", i=i, arm=arm, **metric)
                if arm in ("native", "three"):
                    control = ground[i, arm]
                    if abs(control["kl"]-metric["kl"]) > .001 or max(
                            abs(x-y) for x,y in zip(control["nll"], metric["nll"], strict=True)) > .02:
                        raise ValueError("native decoded control differs")
                print(i, arm, round(metric["kl"], 5), round(metric["nll_excess"], 4), round(perf_counter()-tick, 1), flush=True)
            elapsed = perf_counter() - tick
            write(kind="document_complete", i=i, seconds=elapsed)
            if i == 0:
                residual = metrics["early_residual"]["kl"]
                if residual > .04 and residual > .9 * metrics["early_map"]["kl"]:
                    arms = [a for a in ARMS if a != "donor"]
                write(kind="decision", second=arms, stop=elapsed > 165)
                if elapsed > 165:
                    break
            del rows, maps, reader, core, bank, boundary, lookup
            torch.musa.empty_cache()
        write(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "reference", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
