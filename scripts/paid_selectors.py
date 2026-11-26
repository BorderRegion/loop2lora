"""Compare fixed-budget row selectors through the actual recurrent prompt builder."""

import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import transformers

import real_row_refresh
import recurrent_prefill
from block_replacement import BLOCK, KEEP
from coalesced_refresh import Execution, QueryGroups, check_groups
from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from real_row_refresh import native_build, segments, select_changes
from recurrent_prefill import quality, run_request
from refresh_interval_bound import fixed, price
from refresh_storage import CompactBank, CompactReader


SELECTORS = ("mass", "change_blocks", "change_rows")


def stripes(runs, width):
    groups = []
    for start, end in runs:
        while start < end:
            stripe = start // width
            stop = min(end, (stripe + 1) * width)
            if not groups or groups[-1][0][0] // width != stripe:
                groups.append([])
            groups[-1].append((start, stop))
            start = stop
    return groups


def geometry(rows, spans, n):
    cursor = 0
    billed = 0
    for lo, hi in spans:
        end = bisect_left(rows, hi, lo=cursor)
        if end <= cursor or rows[cursor] != lo or rows[end - 1] != hi - 1:
            raise ValueError("plan omitted rows or extended a boundary")
        width = hi - lo
        billed += (end - cursor) * lo + width * (width + 1) // 2
        cursor = end
    if cursor != len(rows):
        raise ValueError("plan lacks the final rows")
    mask = bytearray((n + 7) // 8)
    for i in rows:
        mask[i // 8] |= 1 << (i % 8)
    return dict(row_bits_le=mask.hex(), active_pairs=sum(i + 1 for i in rows),
                partition_pairs=billed, dense_pairs=n * (n + 1) // 2)


def check():
    n, block, keep = 2112, 8, 352
    gen = torch.Generator().manual_seed(10301)
    a, b = [torch.randn((1, n, 13), generator=gen).bfloat16() for _ in range(2)]
    b[0, n // 2] = 0
    explicit = ((b.float() - a.float()).norm(dim=-1) / (b.float().norm(dim=-1) + 1e-8))[0]
    for tokenwise in (False, True):
        values = explicit if tokenwise else explicit.reshape(-1, block).mean(-1)
        edge = block if tokenwise else 1
        count = keep if tokenwise else keep // block
        middle = sorted(range(edge, len(values)-edge), key=lambda i: -float(values[i]))[:count-2*edge]
        indices = sorted([*range(edge), *middle, *range(len(values)-edge, len(values))])
        if select_changes(a, b, tokenwise, block, keep).tolist() != indices:
            raise ValueError("ranking differs from scalar reference")
        rows = indices if tokenwise else [i for j in indices for i in range(j*block,(j+1)*block)]
        runs = segments(rows, 1)
        for groups in (fixed(runs, 512), stripes(runs, 64)):
            plan = QueryGroups(groups, "cpu")
            reconstructed = []
            for _, _, lo, hi, index in plan.groups:
                reconstructed.extend(range(lo, hi) if index is None else (lo+i for i in index.tolist()))
            if reconstructed != rows:
                raise ValueError("packing changed selected positions")
            spans = [(g[0][0], g[-1][1]) for g in groups]
            info = geometry(rows, spans, n)
            explicit_pairs = sum(i+1 for i in rows)
            for (lo, hi), group in zip(spans, groups, strict=True):
                selected = {i for a0, b0 in group for i in range(a0, b0)}
                explicit_pairs += sum(i-lo+1 for i in range(lo, hi) if i not in selected)
            if explicit_pairs != info["partition_pairs"]:
                raise ValueError("invalid logical pair bill")


def compact_request(model, source, ids, n, selector, prices, device):
    planned = {}
    def choose(runs):
        options = {"gap512": fixed(runs, 512), "stripe4096": stripes(runs, 4096)}
        costs = {k: price(v, prices["pair_cost_s"], prices["overhead_per_run_s"]) for k, v in options.items()}
        best = min(costs, key=costs.get)
        planned.update(plan=best, estimated_s=costs)
        return options[best]

    engine = Execution(device, None, selector, choose if selector == "change_rows" else None)
    with (patch.object(real_row_refresh, "SharedPromptBank", CompactBank),
          patch.object(recurrent_prefill, "SharedPromptReader", CompactReader),
          patch.object(recurrent_prefill, "build", engine)):
        lp, timing = run_request(model, source, ids, n, "fixed", device)
    meta = engine.last.copy()
    if selector == "change_rows":
        rows = meta.pop("row_ids")
    else:
        rows = [i for j in meta.pop("block_ids") for i in range(j*BLOCK, (j+1)*BLOCK)]
    if (len(rows) != KEEP or rows != sorted(set(rows)) or rows[:BLOCK] != list(range(BLOCK))
            or rows[-BLOCK:] != list(range(n-BLOCK, n))):
        raise ValueError("invalid refresh budget or boundary rows")
    meta.update(geometry(rows, meta["spans"], n), **(planned or {"plan": "gap512"}))
    return lp, timing, meta


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    check()
    if args.check:
        print("normalized ranking, budget, split packing and causal pairs verified on CPU")
        return
    start = perf_counter()
    prior = read(args.reference)
    prices = json.loads(args.prices.read_text())
    panel = json.loads(args.panel.read_text())
    if prior[0]["revision"] != REV or prices["revision"] != REV or panel["seed"] != 76001:
        raise ValueError("different model, price calibration, or book panel")
    docs = {r["i"]: r for r in prior if r["kind"] == "document"}
    controls = {(r["i"], r["arm"]): r for r in prior if r["kind"] == "arm"}
    n = prior[0]["prefix"]
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        probe = check_groups(args.device)
        emit(kind="setup", revision=REV, torch=str(torch.__version__), transformers=transformers.__version__,
             device=torch.musa.get_device_name(), prefix=n, keep=KEEP, probe=probe, seed=panel["seed"],
             panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest())
        if probe["relative"] > .012 or probe["max_abs"] > .025:
            emit(kind="complete", reason="explicit causal mask mismatch", seconds=perf_counter()-start)
            return
        model, tok, source = load_ouro(args.ouro, args.device)
        reason = None
        for i, (name, offset, cpu) in enumerate(source_ids(args, tok, count=3)):
            doc = docs[i]
            if (name, offset, digest(cpu), cpu[n:].tolist()) != (
                    doc["name"], doc["char_offset"], doc["token_sha256"], doc["labels"]):
                raise ValueError("different evaluation sequence")
            ids = cpu.to(args.device)
            if i == 0:
                tiny, _ = native_build(model, source, ids[:1024], 1088, "three")
                del tiny
            tick = perf_counter()
            order = ("native", *SELECTORS[i:], *SELECTORS[:i])
            emit(kind="document", i=i, name=name, char_offset=offset, token_sha256=digest(cpu),
                 labels=doc["labels"], order=order)
            for arm in order:
                if arm == "native":
                    teacher, timing = run_request(model, source, ids, n, arm, args.device)
                    lp, meta = teacher, {}
                else:
                    lp, timing, meta = compact_request(model, source, ids, n, arm, prices, args.device)
                metrics = quality(lp, teacher, cpu[n:])
                emit(kind="arm", i=i, arm=arm, **metrics, **timing, refresh=meta)
                print(i, arm, round(metrics["kl"], 5), round(timing["total_s"], 3), flush=True)
                if arm in ("native", "mass"):
                    old = controls[i, "native" if arm == "native" else "fixed"]
                    if (metrics["top"] != old["top"] or abs(metrics["kl"]-old["kl"]) > .001
                            or max(abs(x-y) for x,y in zip(metrics["nll"], old["nll"], strict=True)) > .02):
                        reason = "E083 distributions did not reproduce"
                    if arm == "mass":
                        blocks = old["refresh"]["block_ids"]
                        target = [j for b in blocks for j in range(b*BLOCK, (b+1)*BLOCK)]
                        if geometry(target, old["refresh"]["spans"], n)["row_bits_le"] != meta["row_bits_le"]:
                            reason = "E083 selected addresses did not reproduce"
                if reason:
                    break
            elapsed = perf_counter()-tick
            if not reason and ((i == 0 and elapsed > 105) or (i == 1 and perf_counter()-start > 185)):
                reason = "resource limit"
            emit(kind="document_complete", i=i, seconds=elapsed, reason=reason)
            if reason:
                break
        emit(kind="complete", seconds=perf_counter()-start, reason=reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "reference", "prices"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--device", default="musa")
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args())
