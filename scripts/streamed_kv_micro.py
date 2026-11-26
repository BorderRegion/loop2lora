"""Price direct sparse reads against gathered GEMMs and native SDPA at the actual cache geometry."""

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton

from huginn_runtime import sync
from layer_history import REV
from logit_direction import digest
from packed_third import PackedThird
from recurrent_prefill import SharedPromptBank, prompt_sources
from streamed_kv import aggregate, selected, streamed


SCALE = 1 / sqrt(128)
METHODS = ("eager", "sdpa", "split", "online", "ready")


def fixture(device):
    n, capacity, heads, dim = 32704, 32768, 16, 128
    gen = torch.Generator().manual_seed(126038)
    def random_tensor(shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16).to(device)
    bank = PackedThird(n, capacity, prompt_sources("three"))
    shape = (1, heads, n, dim)
    for source in (0, 1):
        base = [random_tensor(shape) for _ in (0, 1)]
        bank.store(source, 0, *base)
    bank.store(2, 0, *(x + .25 * random_tensor(shape) for x in base))
    for pos in range(n - 1, n + 6):
        bank.pos = pos
        for slot in (0, 24, 48, 72):
            pair = [random_tensor((1, heads, 1, dim)) + slot / 64 for _ in (0, 1)]
            SharedPromptBank.update(bank, *pair, slot, {})
    sets = []
    local = (bank.pos // 16 - 1) * 16
    near = torch.cat((torch.arange(16), torch.arange(local, bank.pos + 1)))
    for _ in range(3):
        ranks = torch.rand((heads, local // 8 - 2), generator=gen)
        blocks = ranks.topk(512).indices.sort(-1).values + 2
        remote = (blocks[:, :, None] * 8 + torch.arange(8)).flatten(1)
        sets.append(torch.cat((near.expand(heads, -1), remote), 1).to(device))
    return bank, sets, random_tensor((1, heads, 1, dim)), torch.arange(heads, device=device)[:, None]


@torch.inference_mode()
def run(args):
    import torch_musa  # noqa: F401
    start = perf_counter()
    torch.set_num_threads(6)
    budget = json.loads(args.budget.read_text())
    single_report = json.loads(args.single.read_text())
    multi_report = json.loads(args.serving.read_text())
    if single_report["revision"] != REV or multi_report["revision"] != REV:
        raise ValueError("different warm decoder")
    single = single_report["arms"]["fused"]["median_last_56_ms"]
    three = multi_report["timing"]["packed3"]["ms_per_step"]
    with args.output.open("x", buffering=1) as out:
        def emit(**data):
            out.write(json.dumps(data, allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, seed=126038, device=torch.musa.get_device_name(), torch=str(torch.__version__),
             triton=triton.__version__, source_sha256={p.name + p.parent.name: digest(p) for p in
                                                       (args.single, args.serving, args.budget)}, rows_per_tile=32,
             cost_source_keys=list(budget), baseline_ms={"1": single, "3": three})
        bank, address_sets, query, heads = fixture(args.device)
        width = address_sets[0].shape[1]
        errors = {family: {m: 0. for m in METHODS} for family in ("plain", "packed")}
        available = set(METHODS)
        for slot in (0, 24, 48, 72):
            family = "packed" if slot >= 48 else "plain"
            long = address_sets[0]
            shortlisted = torch.tensor([0, bank.cut - 1, bank.cut, bank.pos, 9, 3, 21], device=args.device)
            short = shortlisted.expand(len(heads), -1)
            for ids, scale in ((long, 1.), (long, 4.), (short, 1.)):
                k, v = selected(bank, slot, ids, heads)
                q = query * scale
                truth = aggregate(q, k, v, SCALE, "eager").float()
                for method in ("sdpa", "split", "online"):
                    if method not in available:
                        continue
                    if method == "sdpa":
                        try:
                            tested = aggregate(q, k, v, SCALE, "sdpa")
                        except (RuntimeError, NotImplementedError) as e:
                            available.remove(method)
                            emit(kind="unavailable", method=method, message=str(e)[:500])
                            continue
                    else:
                        tested = streamed(bank, slot, ids, q, SCALE, method)
                    err = tested.float() - truth
                    rel = float(err.norm() / truth.norm().clamp_min(1e-12))
                    errors[family][method] = max(rel, errors[family][method])
                    emit(kind="numeric", slot=slot, width=ids.shape[1], sharpness=scale, method=method,
                         relative_rms=rel, max_abs=float(err.abs().max()), exact=bool(torch.equal(tested.float(), truth)))
        timing = {}
        for slot, family in ((0, "plain"), (48, "packed")):
            ready = [selected(bank, slot, ids, heads) for ids in address_sets]
            methods = [m for m in METHODS if m in available]
            def call(method, sample):
                ids = address_sets[sample]
                if method == "ready":
                    return aggregate(query, *ready[sample], SCALE, "eager")
                if method in ("eager", "sdpa"):
                    return aggregate(query, *selected(bank, slot, ids, heads), SCALE, method)
                return streamed(bank, slot, ids, query, SCALE, method)
            for m in methods:
                call(m, 0)
            sync(args.device)
            events = {m: [] for m in methods}
            for repeat in range(24):
                for method in (methods if repeat % 2 == 0 else methods[::-1]):
                    a, b = (torch.musa.Event(enable_timing=True) for _ in (0, 1))
                    a.record()
                    call(method, repeat % len(address_sets))
                    b.record()
                    events[method].append((a, b))
            sync(args.device)
            times = {m: [a.elapsed_time(b) for a, b in vals] for m, vals in events.items()}
            timing[family] = {m: median(t) for m, t in times.items()}
            emit(kind="timing", family=family, width=width, width_variants=len(address_sets),
                 device_ms=times, medians=timing[family])
        supported = {f: [m for m in ("eager", "sdpa") if m in available and errors[f][m] <= .02] for f in timing}
        best = {f: min(supported[f], key=timing[f].get) for f in timing}
        original_saving = 48 * sum(timing[f]["eager"] - timing[f][best[f]] for f in timing)
        comparisons = {}
        for method in ("split", "online"):
            delta = 48 * sum(timing[f][best[f]] - timing[f][method] for f in timing)
            ratios = {}
            for lanes, past in ((1, single), (3, three)):
                reference = past - lanes * original_saving
                ratios[str(lanes)] = reference / (reference - lanes * delta)
            comparisons[method] = dict(predicted_ms_saved_per_lane=delta, predicted_ratios=ratios,
                                       numeric_pass=all(errors[f][method] <= .02 for f in timing))
        valid = [m for m in comparisons if comparisons[m]["numeric_pass"]]
        candidate = max(valid, key=lambda m: comparisons[m]["predicted_ms_saved_per_lane"]) if valid else None
        proceed = candidate is not None and max(comparisons[candidate]["predicted_ratios"].values()) >= 1.15
        emit(kind="complete", controls=best, candidate=candidate, passed=proceed, comparisons=comparisons,
             width=width, seconds=perf_counter() - start)
        print(timing, comparisons, "proceed", proceed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("single", "serving", "budget", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--device", default="musa")
    run(p.parse_args())
