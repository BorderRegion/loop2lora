"""Measure causal depth signals on one ordinary dense pass over an already cached prompt."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import transformers

from core_depth_report import read
from decision_history import paid
from history_probes import pass_once
from huginn_runtime import sync
from layer_history import REV
from natural_lookup import QueryBank
from ouro_frontier import load_ouro
from packed_decisions import Layout, PackedRead, questions
from paired_retrieval import CAPACITY, PREFIX
from prompt_kv import last_prompt
from real_row_refresh import native_build


MODES = ("bare", "exit", "entropy", "mass", "matched", "shifted")
LAYERS = (5, 11, 17, 23)


def read_selected(q, keys, values, idx, scale):
    heads = torch.arange(q.shape[0], device=q.device)[:, None, None]
    k, v = keys[0][heads, idx].float(), values[0][heads, idx].float()
    logits = (q.float()[:, :, None] * k).sum(-1) * scale
    return (logits.softmax(-1)[..., None] * v).sum(-2)


def positions(indices, start, stop, shift):
    span = stop-start
    return start + (indices+span//2) % span if shift else start+indices


def check_cpu():
    gen = torch.Generator().manual_seed(97001)
    q = torch.randn(3, 4, 7, generator=gen)
    k, v = torch.randn(2, 1, 3, 57, 7, generator=gen)
    relative = torch.randint(0, 31, (3,4,6), generator=gen)
    for shifted in (False, True):
        indices = positions(relative, 7, 38, shifted)
        actual = read_selected(q, k, v, indices, 7**-.5)
        expected = torch.empty_like(actual)
        for h in range(3):
            for r in range(4):
                at = [7+(int(j)+(15 if shifted else 0))%31 for j in relative[h,r]]
                score = torch.mv(k[0,h,at], q[h,r]) * 7**-.5
                expected[h,r] = score.softmax(0) @ v[0,h,at]
        if not torch.allclose(actual, expected, atol=1e-6, rtol=1e-6):
            raise ValueError("different per-head address, query or normalized response")


class ProbeRead(PackedRead):
    def __init__(self, layout, bank, mode):
        super().__init__(layout, None, "eager")
        self.bank, self.mode = bank, mode
        self.parts = []

    def __call__(self, module, q, k, v, mask, scaling, dropout=0., **kwargs):
        layer = self.count
        if self.mode not in ("mass", "matched", "shifted") or layer not in LAYERS:
            return super().__call__(module, q, k, v, mask, scaling, dropout, **kwargs)
        self.count += 1
        if module.layer_idx != layer or mask is not None or dropout:
            raise ValueError("unexpected first-pass attention")
        end = self.layout.causal.shape[1]
        k, v = k[:, :, :end], v[:, :, :end]
        score = ((q @ k.transpose(-2, -1)) * scaling).masked_fill_(~self.layout.causal, -torch.inf)
        prob = score.float().softmax(-1)
        out = prob.to(v.dtype) @ v
        start, stop = 16, self.layout.prefix-32
        tail = score[0, :, -12:, start:stop]
        relative = tail.topk(32, dim=-1).indices
        idx = positions(relative, start, stop, self.mode=="shifted")
        if self.mode == "mass":
            self.parts.append(prob[0, :, -12:].gather(-1, idx).sum(-1).mean())
        else:
            q_tail = q[0, :, -12:]
            low = read_selected(q_tail, k, v, idx, scaling)
            deep = read_selected(q_tail, *self.bank.buffers[72+layer], idx, scaling)
            self.parts.append(torch.stack(((deep-low).square().sum(), low.square().sum())))
        return out.transpose(1, 2).contiguous(), None

    def risk(self):
        if len(self.parts)!=len(LAYERS):
            raise ValueError("missing first-pass probe")
        total = torch.stack(self.parts)
        if self.mode == "mass":
            return float(-total.mean())
        numerator, denominator = total.sum(0).unbind()
        return float(numerator/denominator.clamp_min(1e-8))


def first(model, source, bank, tokens, mode, device):
    sync(device)
    start = perf_counter()
    layout = Layout(bank.prefix, len(tokens), device)
    ids = torch.tensor(tokens, device=device)[None]
    h = model.model.embed_tokens(ids)
    rotary = model.model.rotary_emb(h, layout.pos[None])
    reader = ProbeRead(layout, bank, mode)
    with patch.object(source, "eager_attention_forward", reader):
        h = pass_once(model, h, QueryBank(bank, len(tokens)), layout.pos, rotary, 0)
    risk = None
    if mode == "exit":
        risk = -float(model.model.early_exit_gate(h[:, -1:]).float().sigmoid().squeeze())
    elif mode == "entropy":
        lp = model.lm_head(h[:, -1:]).float().log_softmax(-1)
        risk = -float((lp*lp.exp()).sum())
    elif mode!="bare":
        risk = reader.risk()
    if reader.count != 24:
        raise ValueError("incomplete first pass")
    sync(device)
    return h, risk, perf_counter()-start


@torch.inference_mode()
def main(args):
    begin = perf_counter()
    torch.set_num_threads(8)
    check_cpu()
    if args.check:
        print("CPU matched and shifted reads agree with row-by-row calculation")
        return
    prior = read(args.reference)
    tok = transformers.AutoTokenizer.from_pretrained(args.ouro, local_files_only=True)
    spec, contexts = questions(args, tok)
    questions_hash = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    if (prior[0]["revision"]!=REV or questions_hash!=prior[0]["questions_sha256"]
            or json.loads(args.questions.read_text())!=json.loads(json.dumps(spec))):
        raise ValueError("different model or fixed questions")
    controls = {(r["i"],r["swap"],r["query"]):r for r in prior if r["kind"]=="query"}
    model, _, source = load_ouro(args.ouro, args.device)
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, allow_nan=False)+"\n")
        emit(kind="setup", revision=REV, questions_sha256=questions_hash, torch=str(torch.__version__),
             transformers=transformers.__version__, device=torch.musa.get_device_name(),
             reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
             layers=LAYERS, retained=32, content_rows=12, prefix=PREFIX)
        reason = None
        for i, book in enumerate(spec["books"]):
            t_book = perf_counter()
            emit(kind="document", i=i, name=book["name"], variants=book["variants"])
            for swap, cpu in enumerate(contexts[i]):
                tick = perf_counter()
                ids = cpu.to(args.device)
                bank, _ = native_build(model, source, ids, CAPACITY, "native")
                last_prompt(model, source, bank, ids)
                sync(args.device)
                emit(kind="material", i=i, swap=swap, seconds=perf_counter()-tick, cache_bytes=bank.bytes())
                if i==swap==0:
                    for p in MODES:
                        first(model, source, bank, book["questions"][0]["tail_ids"], p, args.device)
                for j, q in enumerate(book["questions"]):
                    offset = (j+2*swap+i) % len(MODES)
                    order = MODES[offset:] + MODES[:offset]
                    times, risks, states = {}, {}, {}
                    for p in order:
                        h, risks[p], times[p] = first(model, source, bank, q["tail_ids"], p, args.device)
                        states[p] = h
                    error = max(float((states[p]-states["bare"]).abs().max()) for p in MODES[1:])
                    lp, _, _ = paid(model, source, bank, None, q["tail_ids"], "14dense", args.device)
                    ref = controls[i,swap,q["id"]]
                    check = abs(float(lp[ref["gold"]])+ref["arms"]["14dense"]["gold_nll"])
                    if error or check>.001 or int(lp.argmax())!=ref["arms"]["14dense"]["top"]:
                        raise ValueError("changed causal first state or E095 paid endpoint")
                    emit(kind="query", i=i, swap=swap, query=q["id"], order=order, seconds=times, risks=risks,
                         first_max_change=error, endpoint_logp_error=check)
                del bank
                torch.musa.empty_cache()
                elapsed = perf_counter()-tick
                emit(kind="variant_complete", i=i, swap=swap, seconds=elapsed)
                print(book["name"], swap, round(elapsed, 2), flush=True)
            elapsed = perf_counter()-t_book
            if i==0 and elapsed>72:
                reason="first book time"
            emit(kind="document_complete", i=i, seconds=elapsed, reason=reason)
            if reason:
                break
        emit(kind="complete", seconds=perf_counter()-begin, reason=reason)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "questions", "reference"):
        p.add_argument(name,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
