"""Compare direct and materialized attention in the same resident 32K Ouro request."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import transformers
import triton

from huginn_runtime import sync
from layer_history import REV, digest
from logit_direction import digest as file_digest
from logit_direction import read
from ouro_decode import decode
from ouro_frontier import load_ouro
from packed_residents import SlabPacked, build_lane
from packed_third import PackedReader
from prefill_dependencies import source_ids
from resident_requests import LastState, memory, replay
from streamed_kv import aggregate, selected, streamed


class StreamReader(PackedReader):
    methods = ("eager", "eager")

    def __call__(self, module, q, k, v, mask, scaling, dropout=0., **kwargs):
        if self.methods == ("eager", "eager"):
            return super().__call__(module, q, k, v, mask, scaling, dropout=dropout, **kwargs)
        slot = self.count
        self.count += 1
        depth, layer = divmod(slot, 24)
        if mask is not None or dropout or module.layer_idx != layer:
            raise ValueError("inconsistent streamed attention slot")
        if depth == 0:
            self.select_first(slot, q, k, v, scaling)
        ids = self.selected[layer]
        method = self.methods[int(depth >= 2)]
        if method in ("eager", "sdpa"):
            val = aggregate(q, *selected(self.bank, slot, ids, self.heads), scaling, method)
        else:
            val = streamed(self.bank, slot, ids, q, scaling, method)
        return val.transpose(1, 2).contiguous(), None


def compare(base, other, gold):
    delta = (base.exp() * (base - other)).sum(-1)
    nll = (base - other).gather(-1, gold[:, None]).flatten()
    same = base.argmax(-1) == other.argmax(-1)
    return dict(kl=delta.tolist(), nll_excess=nll.tolist(), matches=same.tolist(),
                mean_kl=float(delta.mean()), max_kl=float(delta.max()), mean_nll_excess=float(nll.mean()),
                top_matches=int(same.sum()))


def acceptable(stats):
    return stats["top_matches"] >= 23 and stats["max_kl"] <= .002 and stats["mean_nll_excess"] <= .05


def free(model, source, lane, device):
    logp = [lane.first.float().cpu().reshape(-1)]
    tokens = [int(logp[0].argmax())]
    n = lane.bank.prefix
    first = lane.ids.new_tensor(tokens).reshape(1, 1)
    positions = torch.arange(n, n + 31, device=device)
    sync(device)
    start = perf_counter()
    with patch.object(source, "eager_attention_forward", lane.reader):
        for i in range(31):
            lane.bank.pos = n + i
            lane.reader.begin(n + i)
            scores = decode(model, lane.bank, first, positions[i:i + 1], 4).float().log_softmax(-1)
            if lane.reader.count != 96:
                raise ValueError("missing a recurrent visit in free generation")
            first = scores.argmax(-1).reshape(1, 1)
            tokens.append(int(first))
            logp.append(scores.cpu().reshape(-1))
    sync(device)
    return tokens, torch.stack(logp), perf_counter() - start


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(6)
    micro, reference = read(args.micro), read(args.reference)
    choice = micro[-1]
    if (choice["kind"] != "complete" or not choice["passed"] or reference[0]["revision"] != REV
            or file_digest(args.panel) != reference[0]["panel_sha256"]):
        raise ValueError("microbenchmark or pinned book panel differs")
    doc = next(r for r in reference if r["kind"] == "document" and r["i"] == 0)
    ref = next(r for r in reference if r["kind"] == "arm" and r["arm"] == "packed" and r["i"] == 0)
    methods = {"native": ("eager", "eager"), "strong": tuple(choice["controls"][f] for f in ("plain", "packed")),
               "stream": (choice["candidate"],) * 2}
    if args.precision_check:
        methods["precision"] = ("split", "split")
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, micro_sha256=file_digest(args.micro), panel_sha256=file_digest(args.panel),
             reference_sha256=file_digest(args.reference), methods=methods, steps=24, torch=str(torch.__version__),
             transformers=transformers.__version__, triton=triton.__version__, full_warmup=args.precision_check)
        model, tokenizer, source = load_ouro(args.ouro, args.device)
        name, offset, cpu = next(source_ids(args, tokenizer, count=1))
        n = len(cpu) - 64
        if (digest(cpu), offset, name, cpu[n:].tolist()) != (doc["token_sha256"], doc["char_offset"], doc["name"], doc["labels"]):
            raise ValueError("different long text")
        ids = cpu.to(args.device)
        lane = build_lane(model, source, ids, SlabPacked, LastState(3))
        lane.reader = StreamReader(lane.bank, model, args.device)
        if int(lane.first.argmax()) != ref["top"][0] or abs(float(-lane.first[int(cpu[n])]) - ref["nll"][0]) > .001:
            raise ValueError("first prediction differs from the packed reference")
        emit(kind="document", name=name, char_offset=offset, token_sha256=digest(cpu), prefix=n,
             cache_bytes=lane.bank.bytes(), directory_bytes=lane.reader.means.bytes(), **memory())
        active = ["native", "stream"] if methods["native"] == methods["strong"] else ["native", "strong", "stream"]
        if args.precision_check:
            active.append("precision")
        for label in active:
            lane.reader.methods = methods[label]
            steps = 24 if args.precision_check else 5
            _, seconds, times = replay(model, source, [lane], steps, args.device)
            emit(kind="warmup", method=label, seconds=seconds, step_s=times)
        outputs, seconds = {}, {label: [] for label in active}
        gold = cpu[n + 1:n + 25]
        for order in (active, active[::-1]):
            for label in order:
                lane.reader.methods = methods[label]
                lp, wall, times = replay(model, source, [lane], 24, args.device)
                lp = lp[:, 0]
                nll = -lp.gather(-1, gold[:, None]).flatten()
                if label in outputs and not torch.equal(outputs[label], lp):
                    raise ValueError(f"repeat changed the conditional distribution for {label}")
                outputs[label] = lp
                seconds[label].append(wall)
                emit(kind="timing", method=label, seconds=wall, step_s=times,
                     top=lp.argmax(-1).tolist(), nll=nll.tolist())
                if label == "native" and (lp.argmax(-1).tolist() != ref["top"][1:25] or
                        max(abs(a - b) for a, b in zip(nll.tolist(), ref["nll"][1:25])) > .002):
                    raise ValueError("materialized reader differs from E106")
        strong = "strong" if "strong" in outputs else "native"
        fidelity = {k: compare(outputs["native"], v, gold) for k, v in outputs.items()}
        qualified = [k for k in ("native", strong) if acceptable(fidelity[k])]
        control = min(qualified, key=lambda label: sum(seconds[label]))
        speed = sum(seconds[control]) / sum(seconds["stream"])
        paired = compare(outputs[control], outputs["stream"], gold)
        passed = speed >= 1.15 and acceptable(fidelity["stream"]) and acceptable(paired)
        emit(kind="conditional", control=control, ms_per_token={k: sum(v) * 1000 / 48 for k, v in seconds.items()},
             speed=speed, vs_native=fidelity, vs_strong=paired, passed=passed)
        free_label = "stream"
        if args.precision_check:
            pstats = compare(outputs[control], outputs["precision"], gold)
            pspeed = sum(seconds[control]) / sum(seconds["precision"])
            pqualified = pspeed >= 1.15 and acceptable(fidelity["precision"]) and acceptable(pstats)
            emit(kind="precision_compare", control=control, speed=pspeed, vs_strong=pstats, passed=pqualified)
            if pqualified and (not passed or pspeed > speed):
                passed, free_label = True, "precision"
        if passed:
            free_runs = {}
            for label in (control, free_label):
                lane.reader.methods = methods[label]
                tokens, lp, wall = free(model, source, lane, args.device)
                free_runs[label] = tokens, lp, wall
                emit(kind="free", method=label, tokens=tokens, seconds_for_31_decode_steps=wall)
            tokens, base, t1 = free_runs[control]
            other, candidate, t2 = free_runs[free_label]
            common = next((i for i, (a, b) in enumerate(zip(tokens, other)) if a != b), len(tokens))
            comparable = min(common + 1, len(tokens))
            drift = (base[:comparable].exp() * (base[:comparable] - candidate[:comparable])).sum(-1)
            emit(kind="free_compare", method=free_label, identical_prefix=common, paired_contexts=comparable,
                 kl=drift.tolist(), speed=t1 / t2)
        emit(kind="complete", seconds=perf_counter() - start, reason=None)
        print(control, speed, paired["top_matches"], paired["max_kl"], "free gate", passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("ouro", "texts", "panel", "reference", "micro", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--device", default="musa")
    p.add_argument("--precision-check", action="store_true")
    run(p.parse_args())
