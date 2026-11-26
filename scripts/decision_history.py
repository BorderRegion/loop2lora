"""Factor the last query row's fourth real Ouro pass into history, state and remote read."""

import argparse
import hashlib
from itertools import product
import json
from math import log
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers

from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import pass_once
from huginn_runtime import sync
from layer_history import REV
from natural_lookup import QueryBank
from ouro_frontier import load_ouro
from packed_decisions import Layout, PackedRead, distribution_kl, packed, questions
from packed_numerics import NumericRead
from paired_retrieval import CAPACITY, PREFIX
from prompt_kv import last_prompt
from real_row_refresh import native_build


PAID = ("full4", "14wide", "14last", "14dense", "134dense", "fp32", "sdpa")
SHA = "a9d877e634af62450b04cd27f1eb6490828a24d99322d6bba4cc50ac6e098880"


def masks_for_rows(causal, wide, history_full, last_full):
    if history_full == last_full:
        return causal if last_full else wide
    full = causal.expand_as(wide)
    earlier, last = (full, wide) if history_full else (wide, full)
    return torch.cat((earlier[:, :-1], last[:, -1:]), dim=1)


def js(left, right):
    mixture = torch.logaddexp(left, right) - log(2)
    return (distribution_kl(left, mixture) + distribution_kl(right, mixture)) / 2


def check_cpu():
    gen = torch.Generator().manual_seed(95001)
    layout = Layout(128, 29, "cpu")
    wide = layout.mask(torch.randn(3, 29, 16, generator=gen), "wide", 4)
    if not wide[:, -1, 128:].all():
        raise ValueError("the remote intervention also drops a question token")
    causal = layout.causal.expand_as(wide)
    q, k, v = [torch.randn(3, n, 5, generator=gen) for n in (29, 157, 157)]
    for h, r in product((0, 1), repeat=2):
        mask = masks_for_rows(layout.causal, wide, h, r).expand_as(wide)
        expected = torch.stack([(causal if (r if j == 28 else h) else wide)[:, j] for j in range(29)], 1)
        if not torch.equal(mask, expected) or (mask & ~causal).any():
            raise ValueError("incorrect row mask")
        def attention(values):
            return (q @ k.transpose(-2, -1)).masked_fill(~mask, -torch.inf).softmax(-1) @ values
        changed = v.clone()
        changed[:, -1] += 11
        if not torch.equal(attention(changed)[:, :-1], attention(v)[:, :-1]):
            raise ValueError("an earlier row saw the decision row")
    p, t, u = torch.randn(3, 31, dtype=torch.float64, generator=gen).log_softmax(-1)
    mix = torch.logaddexp(p, t) - log(2)
    excess = (distribution_kl(p, u) + distribution_kl(t, u)) / 2 - js(p, t)
    if abs(excess - distribution_kl(mix, u)) > 1e-12:
        raise ValueError("incorrect KL decomposition for a context-independent answer")


class LastOnly(PackedRead):
    def __call__(self, module, *args, **kwargs):
        if self.count >= 24:
            self.masks[module.layer_idx][:, -1] = self.layout.causal[-1]
        return super().__call__(module, *args, **kwargs)


class RowIntervention(PackedRead):
    def __init__(self, layout, original, h, r):
        super().__init__(layout, None, "eager" if h and r else "wide")
        self.count = 24
        self.original, self.h, self.r = original, h, r

    def __call__(self, module, *args, **kwargs):
        layer = module.layer_idx
        if self.policy != "eager":
            self.masks[layer] = masks_for_rows(self.layout.causal, self.original[layer], self.h, self.r)
        return super().__call__(module, *args, **kwargs)


def head(model, h):
    return model.lm_head(h[0, -1:])[0].float().log_softmax(-1).cpu()


def paid(model, source, bank, means, tokens, policy, device):
    if policy in ("fp32", "sdpa"):
        lp, seconds = packed(model, source, bank, None, tokens, policy, device, NumericRead)
        return lp, seconds, None
    sync(device)
    start = perf_counter()
    ids = torch.tensor(tokens, device=device)[None]
    layout = Layout(bank.prefix, len(tokens), device)
    live = QueryBank(bank, len(tokens))
    extra = None
    if policy == "full4":
        reader = PackedRead(layout, None, "eager")
        model.model.total_ut_steps = 4
        with patch.object(source, "eager_attention_forward", reader):
            _, states, _ = model.model(input_ids=ids, past_key_values=live, use_cache=True,
                                       position_ids=layout.pos[None], cache_position=layout.pos,
                                       attention_mask={"full_attention": None})
        h = states[-1]
        extra = states[2]
        passes = 4
    else:
        depths = (0, 2, 3) if policy == "134dense" else (0, 3)
        passes = len(depths)
        klass = LastOnly if policy == "14last" else PackedRead
        reader = klass(layout, means, "eager" if policy.endswith("dense") else "wide")
        h = model.model.embed_tokens(ids)
        rotary = model.model.rotary_emb(h, layout.pos[None])
        with patch.object(source, "eager_attention_forward", reader):
            for depth in depths:
                h = pass_once(model, h, live, layout.pos, rotary, depth)
                if depth == 0 and policy == "14wide":
                    extra = (h, reader.masks, rotary, layout)
    if reader.count != 24 * passes:
        raise ValueError("incomplete paid question")
    lp = head(model, h)
    sync(device)
    return lp, perf_counter() - start, extra


def factorial(model, source, bank, first, third, outputs):
    shallow, masks, rotary, layout = first
    if not layout.near[-1, bank.prefix:].all():
        raise ValueError("not all question history is mandatory at the last row")
    live = QueryBank(bank, len(layout.pos))
    earlier = {}
    max_earlier = 0.
    checks = {}
    for h, b, r in product((0, 1), repeat=3):
        tag = f"{h}{b}{r}"
        state = torch.cat(((third if h else shallow)[:, :-1], (third if b else shallow)[:, -1:]), 1)
        reader = RowIntervention(layout, masks, h, r)
        with patch.object(source, "eager_attention_forward", reader):
            out = pass_once(model, state, live, layout.pos, rotary, 3)
        if reader.count != 48:
            raise ValueError("incomplete intervention")
        if h in earlier:
            max_earlier = max(max_earlier, float((earlier[h] - out[:, :-1]).abs().max()))
        else:
            earlier[h] = out[:, :-1].clone()
        lp = head(model, out)
        if tag in ("000", "001", "111"):
            ref = outputs[{"000": "14wide", "001": "14last", "111": "full4"}[tag]]
            checks[tag] = float((ref - lp).abs().max())
            if checks[tag] > .001 or int(ref.argmax()) != int(lp.argmax()):
                raise ValueError(f"independent endpoint mismatch at {tag}: {checks[tag]}")
        outputs[tag] = lp
    if max_earlier != 0.:
        raise ValueError(f"an intervention on the final row changed earlier rows: {max_earlier}")
    return dict(independent_max_logp=checks, earlier_max=max_earlier)


def measure(model, source, bank, means, q, order, swap, prior, device):
    outputs, times, material = {}, {}, {}
    for policy in order:
        lp, seconds, extra = paid(model, source, bank, means, q["tail_ids"], policy, device)
        outputs[policy], times[policy] = lp, seconds
        if extra is not None:
            material[policy] = extra
    gold, foil = (q["foil"], q["gold"]) if swap else (q["gold"], q["foil"])
    base = outputs["full4"]
    if (int(base.argmax()) != prior["top"] or abs(float(base[gold] - base[foil]) - prior["margin"]) > .001
            or abs(float(base[gold]) - prior["gold_logp"]) > .001):
        raise ValueError("different ordinary E089 teacher")
    checks = factorial(model, source, bank, material["14wide"], material["full4"], outputs)
    results = {p: dict(margin=float(lp[gold] - lp[foil]), gold_nll=-float(lp[gold]), top=int(lp.argmax()),
                       gold_rank=1+int((lp > lp[gold]).sum()), kl=distribution_kl(base, lp),
                       kl_from_fp32=distribution_kl(outputs["fp32"], lp)) for p, lp in outputs.items()}
    return dict(gold=gold, foil=foil, arms=results, seconds=times, checks=checks), outputs["fp32"]


@torch.inference_mode()
def main(args):
    begin = perf_counter()
    torch.set_num_threads(8)
    check_cpu()
    if args.check:
        print("CPU row interventions and JS identity passed")
        return
    old = read(args.reference)
    tok = transformers.AutoTokenizer.from_pretrained(args.ouro, local_files_only=True)
    spec, contexts = questions(args, tok)
    if (json.loads(args.questions.read_text()) != json.loads(json.dumps(spec)) or old[0]["revision"] != REV
            or hashlib.sha256(args.questions.read_bytes()).hexdigest() != SHA or old[0]["questions_sha256"] != SHA):
        raise ValueError("unexpected frozen inputs")
    control = {(r["i"], r["swap"], r["query"]): r["arms"]["full"] for r in old if r["kind"] == "answer"}
    model, _, source = load_ouro(args.ouro, args.device)
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, torch=str(torch.__version__), transformers=transformers.__version__,
             device=torch.musa.get_device_name(), prefix=PREFIX, questions_sha256=SHA, policies=PAID,
             panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),
             reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest())
        reason = None
        for i, book in enumerate(spec["books"]):
            t_book = perf_counter()
            emit(kind="document", i=i, name=book["name"], variants=book["variants"], token_sha256=book["token_sha256"])
            original = {}
            for swap, cpu in enumerate(contexts[i]):
                tick = perf_counter()
                ids = cpu.to(args.device)
                bank, _ = native_build(model, source, ids, CAPACITY, "native")
                last_prompt(model, source, bank, ids)
                sync(args.device)
                prefilled = perf_counter()
                means = BlockMeans(SimpleNamespace(prefix=bank.prefix, buffers=bank.buffers[:24]), keys_only=True)
                sync(args.device)
                emit(kind="material", i=i, swap=swap, build_s=prefilled-tick, index_s=perf_counter()-prefilled,
                     cache_bytes=bank.bytes())
                if i == swap == 0:
                    for p in PAID:
                        paid(model, source, bank, means, book["questions"][0]["tail_ids"], p, args.device)
                for j, q in enumerate(book["questions"]):
                    shift = (j + 2*swap + i) % len(PAID)
                    order = PAID[shift:] + PAID[:shift]
                    info, target = measure(model, source, bank, means, q, order, swap,
                                           control[i, swap, q["id"]], args.device)
                    emit(kind="query", i=i, swap=swap, query=q["id"], order=order, **info)
                    if swap:
                        emit(kind="pair", i=i, query=q["id"], fp32_js=js(original[q["id"]], target))
                    else:
                        original[q["id"]] = target
                del bank, means
                torch.musa.empty_cache()
                duration = perf_counter() - tick
                emit(kind="variant_complete", i=i, swap=swap, seconds=duration)
                print(book["name"], swap, round(duration, 2), flush=True)
            elapsed = perf_counter() - t_book
            if i == 0 and elapsed > 130:
                reason = "first book time"
            emit(kind="document_complete", i=i, seconds=elapsed, reason=reason)
            if reason:
                break
        emit(kind="complete", seconds=perf_counter()-begin, reason=reason)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "questions", "reference"):
        p.add_argument(name, type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--device", default="musa")
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
