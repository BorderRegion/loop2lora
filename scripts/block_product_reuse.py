"""Reuse the grouped dot products of four exact anchor passes on the same token."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from candidate_margins import documents
from causal_control import REV
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from midpoint_response import token_digest
from quantized_membership_capture import SignedLinear, selected_metrics
from return_head import coda
from weight_span import normal_codebook


WIDTH = 128
ANCHORS = 4
ARMS = ("native", "last", "global", "block_only", "block")
MAX_MEMORY = 45 * 2**30


def grouped_partials(x, weight):
    """Materialize the BF16 result of every 128-channel partial dot product."""
    tokens, groups, width = x.shape
    outputs, inputs = weight.shape
    values = x.transpose(0, 1).contiguous()
    table = x.new_empty(tokens, groups, outputs)
    for start in range(0, outputs, 4096):
        sl = slice(start, min(start + 4096, outputs))
        panel = F.pad(weight[sl], (0, groups * width - inputs)).reshape(-1, groups, width)
        products = torch.bmm(values, panel.permute(1, 2, 0).contiguous())
        table[:, :, sl] = products.transpose(0, 1)
    return table


class AnchorSpan:
    def __init__(self, inputs, width):
        tokens, size = inputs[0].shape
        self.size = size
        self.width = width
        self.groups = (size + width - 1) // width
        values = [self.group(x) for x in inputs]
        self.vectors = torch.stack(values, dim=2)
        v = self.vectors.float().reshape(-1, ANCHORS, width)
        gram = torch.bmm(v, v.transpose(1, 2)).reshape(tokens, self.groups, ANCHORS, ANCHORS)
        eigenvalues, basis = np.linalg.eigh(gram.cpu().double().numpy())
        retain = (eigenvalues > 0) & (eigenvalues >= 1e-6 * eigenvalues[..., -1:])
        reciprocal = np.divide(1., eigenvalues, out=np.zeros_like(eigenvalues), where=retain)
        inverse = (basis * reciprocal[..., None, :]) @ basis.swapaxes(-1, -2)
        self.inverse = torch.from_numpy(inverse.astype(np.float32)).to(inputs[0].device)

    def group(self, x):
        return F.pad(x, (0, self.groups * self.width - self.size)).reshape(len(x), self.groups, self.width)

    def project(self, x):
        current = self.group(x)
        dots = (self.vectors.float() * current[:, :, None].float()).sum(-1)
        c = (self.inverse * dots.unsqueeze(-2)).sum(-1).to(x.dtype)
        rebuilt = (self.vectors.float() * c.float().unsqueeze(-1)).sum(2)
        return c, rebuilt.flatten(1)[:, :self.size]


def relative(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


class ProductLayer(SignedLinear):
    def __init__(self, module, levels):
        super().__init__(module, levels)
        self.reset()

    def reset(self):
        self.inputs = []
        self.outputs = []
        self.partials = []
        self.spans = {}
        self.audit = {}
        self.check_sites = False
        self.mode = "native"
        self.depth = 0

    def prepare(self):
        self.spans = {"block": AnchorSpan(self.inputs, WIDTH), "global": AnchorSpan(self.inputs, self.inputs[0].shape[-1])}

    def check_partial(self, x, table):
        rng = np.random.default_rng(198001 + self.depth)
        _, groups, outputs = table.shape
        row, group = len(x) // 2, int(rng.integers(groups))
        out = sorted(rng.choice(outputs, 24, replace=False).tolist())
        lo, hi = group * WIDTH, min((group + 1) * WIDTH, x.shape[-1])
        w = self.banks[4][out, lo:hi].float().cpu().numpy().astype(np.float64)
        expected = w @ x[row, lo:hi].float().cpu().numpy().astype(np.float64)
        got = table[row, group, out].float().cpu().numpy()
        err = float(np.linalg.norm(expected-got) / max(1e-12,np.linalg.norm(expected)))
        self.audit["cpu_partial_relative"] = max(self.audit.get("cpu_partial_relative", 0.), err)
        if err > .008:
            raise ValueError(f"Grouped partial differs from independent CPU dot products: {err}")

    def check_projection(self, x, coefficients, represented):
        span = self.spans["block"]
        row, group = len(x) // 2, span.groups // 2
        vectors = span.vectors[row, group].float().cpu().numpy().astype(np.float64)
        target = span.group(x)[row, group].float().cpu().numpy().astype(np.float64)
        c = np.linalg.lstsq(vectors.T, target, rcond=.001)[0]
        used = coefficients[row, group].float().cpu().numpy().astype(np.float64)
        err = float(np.linalg.norm((used-c) @ vectors) / max(1e-12,np.linalg.norm(target)))
        self.audit["cpu_projection_relative"] = max(self.audit.get("cpu_projection_relative", 0.), err)
        if err > .025:
            raise ValueError(f"Block projection differs from independent SVD: {err}")

    def __call__(self, incoming):
        x = incoming.flatten(0, 1)
        if self.mode in ("native", "capture"):
            y = F.linear(incoming, self.banks[4])
            if self.mode == "capture":
                self.inputs.append(x)
                self.outputs.append(y.flatten(0, 1))
                pad = (-x.shape[-1]) % WIDTH
                table = grouped_partials(F.pad(x, (0, pad)).reshape(len(x), -1, WIDTH), self.banks[4])
                self.partials.append(table)
                if self.check_sites:
                    self.check_partial(x, table)
            return y
        if self.mode == "last":
            delta = (x.float()-self.inputs[-1].float()).to(x.dtype)
            y = self.outputs[-1].float() + F.linear(delta, self.banks[1]).float()
            return y.to(x.dtype).view(*incoming.shape[:-1], -1)

        block = self.mode != "global"
        coefficients, represented = self.spans["block" if block else "global"].project(x)
        parts = self.partials if block else [y.unsqueeze(1) for y in self.outputs]
        y = torch.zeros_like(self.outputs[0], dtype=torch.float32)
        for i, values in enumerate(parts):
            weights = coefficients[:, :, i].unsqueeze(1).contiguous()
            y += torch.bmm(weights, values).squeeze(1).float()
        delta = (x.float() - represented).to(x.dtype)
        if self.depth in (5, 8) and self.mode in ("block", "global"):
            ix = [0, len(x) // 2, len(x)-1]
            h = F.linear(x[ix], self.banks[4]).float()
            direct = F.linear(represented[ix].to(x.dtype), self.banks[4]).float()
            low = F.linear(delta[ix], self.banks[1]).float()
            self.audit[f"{self.mode}_{self.depth}"] = dict(
                residual_energy=float(delta[ix].float().square().sum() / x[ix].float().square().sum().clamp_min(1e-12)),
                relative_to_high=relative(y[ix] + low, h), partial_vs_dense=relative(y[ix], direct))
            if block and self.check_sites:
                self.check_projection(x, coefficients, represented)
        if self.mode != "block_only":
            y += F.linear(delta, self.banks[1]).float()
        return y.to(x.dtype).view(*incoming.shape[:-1], -1)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    upstream = read(args.capture)
    saved = np.load(args.reference, allow_pickle=False)
    if (upstream[0]["revision"] != REV or upstream[-1]["metrics_sha256"] != digest(args.reference)
            or digest(args.books) != upstream[0]["books_sha256"]
            or digest(args.assets/"test.parquet") != upstream[0]["wiki_sha256"]):
        raise ValueError("Changed model, data or baseline")
    records = {(r["domain"], r["i"]): r for r in upstream[1:-1]}
    model, tokenizer = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    modules = [m for block in model.transformer.core_block for m in (block.attn.Wqkv, block.attn.proj, block.mlp.fc, block.mlp.proj)]
    levels = {4: normal_codebook(4)}
    layers = [ProductLayer(m, levels) for m in modules]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.out/"capture.jsonl").open("x", buffering=1) as log, ExitStack() as installed:
        def emit(**r):
            log.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        for layer in layers:
            installed.enter_context(patch.object(layer.module, "forward", layer))
        emit(kind="setup", revision=REV, wiki_revision=upstream[0]["wiki_revision"],
             wiki_sha=upstream[0]["wiki_sha256"], pg_sha=upstream[0]["books_sha256"],
             torch=str(torch.__version__), transformers=transformers.__version__, card=torch.musa.get_device_name(),
             group_width=WIDTH, hashes={str(p):digest(p) for p in (args.protocol,args.capture,args.reference,Path(__file__))})
        for domain, i, meta, cpu in documents(args, tokenizer):
            rec = records[domain, i]
            use = (saved["domain"] == domain) & (saved["document"] == i)
            if rec["meta"] != meta or token_digest(cpu) != rec["token_sha256"] or saved["position"][use].tolist() != rec["positions"]:
                raise ValueError("Wrong document or score positions")
            raw = args.teacher/rec["teacher_file"]
            if digest(raw) != rec["teacher_sha256"]:
                raise ValueError("Teacher input changed")
            with np.load(raw, allow_pickle=False) as f:
                bits = np.ascontiguousarray(f["bits"][:, 2])
            teacher = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).to("musa").float().log_softmax(-1)
            ids = cpu.to("musa")
            pos = torch.arange(len(ids)-1, device=ids.device)
            keep = torch.tensor(rec["positions"], device=ids.device)
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(ids[None, :-1], position_ids=pos)
            h = initial(model, e, rec["seed"])
            labels = ids[1:][keep]
            r = {k:saved[k][use] for k in ("domain","document","position","target","teacher_top")}
            np.testing.assert_array_equal(r["target"], labels.cpu().numpy())
            np.testing.assert_array_equal(r["teacher_top"], teacher.argmax(-1).cpu().numpy())
            ref_error = 0.

            def score(name, state, ref=None):
                nonlocal ref_error
                measured = selected_metrics(coda(model, state, freq)[0, keep], teacher, labels)
                for field, a in measured.items():
                    r[name+"__"+field] = a
                    if ref:
                        target = saved[ref+"__"+field][use]
                        if field == "top":
                            np.testing.assert_array_equal(a, target)
                        else:
                            ref_error = max(ref_error, float(np.abs(a-target).max()))

            for layer in layers:
                layer.reset()
                layer.check_sites = i == 0
                layer.mode = "capture"
            for depth in range(1, 5):
                for layer in layers:
                    layer.depth = depth
                h = step(model, h, e, freq, depth)
            anchor = h
            score("native4", h, "q4_4")
            for layer in layers:
                layer.prepare()
            for arm in ARMS:
                h = anchor
                for depth in range(5, 9):
                    for layer in layers:
                        layer.mode, layer.depth = arm, depth
                    h = step(model, h, e, freq, depth)
                    if depth in (6, 8):
                        ref = {"native": "q4_", "last": "anchor_"}.get(arm)
                        score(arm+str(depth), h, ref+str(depth) if ref else None)
            if ref_error > 2e-5:
                raise ValueError(f"Stored depth controls differ: {ref_error}")
            peak = torch.musa.max_memory_allocated()
            if peak > MAX_MEMORY:
                raise MemoryError(f"Registered memory budget exceeded: {peak}")
            emit(kind="document", domain=domain, i=i, seed=rec["seed"], token_sha=rec["token_sha256"],
                 positions=len(keep), reference_error=ref_error, layers=[l.audit for l in layers],
                 elapsed=perf_counter()-start, peak_bytes=peak)
            rows.append(r)
            for layer in layers:
                layer.reset()
        dest = args.out/"positions.npz"
        with dest.open("xb") as f:
            np.savez_compressed(f, **{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
        sync("musa")
        emit(kind="complete", positions=sum(len(r["target"]) for r in rows), seconds=perf_counter()-start,
             peak_bytes=torch.musa.max_memory_allocated(), rows_sha=digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","books","capture","reference","teacher","protocol","out"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
