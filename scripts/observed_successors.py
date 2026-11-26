"""Bound depth correction from already revealed successors on fixed causal Huginn prefixes."""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from candidate_margins import documents, readout
from causal_control import REV
from gate_curvature import ordered_candidates
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from return_head import coda


def history_routes(attention):
    n = len(attention)
    pos = torch.arange(n, device=attention.device)
    past = pos[:, None] > pos
    weights = attention * past
    total = weights.sum(1, keepdim=True)
    if n > 1 and (total[1:] <= 0).any():
        raise ValueError("historical attention mass vanished")
    weights = weights / total.masked_fill(total == 0, 1)
    reverse_index = (pos[:, None] - 1 - pos).clamp_min(0)
    reversed_weights = weights.gather(1, reverse_index) * past
    uniform = past.to(attention.dtype) / pos.clamp_min(1)[:, None]
    return weights, uniform, reversed_weights


def earlier_mask(ids, vocab, device):
    seen = np.zeros(vocab, dtype=bool)
    result = np.zeros((len(ids), vocab), dtype=bool)
    for t, tokens in enumerate(ids):
        result[t] = seen
        seen[tokens] = True
    return torch.from_numpy(result).to(device)


def scores(logp, teacher, prob, labels):
    return dict(kl=(prob * (teacher - logp)).sum(1).tolist(),
                chosen=logp.argmax(1).tolist(), nll=(-logp.gather(1, labels[:, None])[:, 0]).tolist())


class Tail:
    """After free scores on the selected words, only conditional KL on the complement remains."""

    def __init__(self, base, teacher, prob, free):
        self.free = free
        self.base = base.masked_fill(free, -torch.inf)
        excluded = teacher.masked_fill(free, -torch.inf)
        self.log_mass = excluded.logsumexp(1, keepdim=True)
        if not torch.isfinite(self.log_mass).all():
            raise ValueError("empty complement")
        self.target = (excluded - self.log_mass).exp()
        self.mass = self.log_mass.exp()[:, 0]
        self.teacher = teacher
        self.prob = prob

    def complete(self, tail_logits):
        conditional = tail_logits.log_softmax(1)
        return torch.where(self.free, self.teacher, conditional + self.log_mass)

    def lexical(self, y, labels):
        row = torch.arange(len(y), device=y.device)
        inside = self.free[row, y]
        answer = scores(self.complete(self.base), self.teacher, self.prob, labels)
        return dict(**answer, support=self.free.sum(1).tolist(), mass=(self.prob * self.free).sum(1).tolist(),
                    teacher_inside=inside.tolist(), reachable=(inside | (self.base.argmax(1) == y)).tolist())

    def line(self, direction, labels):
        low_value = direction.masked_fill(self.free, torch.inf).amin(1)
        high_value = direction.masked_fill(self.free, -torch.inf).amax(1)
        span = high_value - low_value
        scale = span.masked_fill(span == 0, 1)
        d = (direction - (low_value + high_value)[:, None] * .5) / scale[:, None]
        d = d.masked_fill(self.free, 0)
        target_mean = (self.target * d).sum(1)

        def derivative(a):
            return ((self.base + a[:, None] * d).softmax(1) * d).sum(1) - target_mean

        low = torch.where(span != 0, -torch.ones_like(span), torch.zeros_like(span))
        high = -low
        for _ in range(24):
            left, right = derivative(low) > 0, derivative(high) < 0
            if not (left | right).any().item():
                break
            low = torch.where(left, low * 2, low)
            high = torch.where(right, high * 2, high)
        else:
            raise ValueError("could not enclose the KL minimizer")
        for _ in range(16):
            mid = (low + high) * .5
            ascend = derivative(mid) >= 0
            low = torch.where(ascend, low, mid)
            high = torch.where(ascend, mid, high)
        mid = (low + high) * .5
        lp = self.complete(self.base + mid[:, None] * d)
        gap = self.mass * derivative(mid).abs() * (high - low) * .5
        if not torch.isfinite(lp).all() or gap.max() > .0002:
            raise ValueError("convex lower bound is insufficiently tight")
        return dict(**scores(lp, self.teacher, self.prob, labels), gain=(mid / scale).tolist(), kl_gap=gap.tolist())


def native(model, cpu, seed, device):
    pos = torch.arange(len(cpu) - 1, device=device)
    freq = model.freqs_cis.index_select(1, pos)
    e, _ = model.embed_inputs(cpu[None, :-1].to(device), position_ids=pos)
    h = initial(model, e, seed)
    native_logits, states = {}, {}
    routing = []
    original = F.scaled_dot_product_attention
    visits = 0

    def observe(q, k, v, *args, **kwargs):
        nonlocal visits
        visits += 1
        output = original(q, k, v, *args, **kwargs)
        if visits == len(model.transformer.coda):
            a = (q.float() @ k.float().transpose(-1, -2)) / sqrt(q.shape[-1])
            prob = a.masked_fill(pos[:, None] < pos, -torch.inf).softmax(-1)
            ref = prob @ v.float()
            err = float((output.float() - ref).norm() / ref.norm().clamp_min(1e-6))
            if err > .012:
                raise ValueError(f"independent attention differs by {err}")
            routing.extend([prob[0].mean(0), err])
        return output

    for depth in range(1, 9):
        h = step(model, h, e, freq, depth)
        if depth == 4:
            with patch.object(F, "scaled_dot_product_attention", observe):
                states[4], native_logits[4] = readout(model, h, freq)
        elif depth == 8:
            states[8], native_logits[8] = readout(model, h, freq)
        elif depth in (5, 6):
            native_logits[depth] = coda(model, h, freq)[0]
    if visits != len(model.transformer.coda) or len(routing) != 2:
        raise ValueError("missing last causal Coda routing")
    return native_logits, states, routing


def check():
    gen = torch.Generator().manual_seed(139)
    base = torch.randn(4, 9, generator=gen, dtype=torch.float64)
    raw = torch.randn(4, 9, generator=gen, dtype=torch.float64)
    raw[0] = 3
    labels = torch.tensor([0, 8, 3, 6])
    allowed = earlier_mask([[0], [0, 5], [4, 6], [8]], 9, "cpu")
    if allowed[0].any() or allowed[2].nonzero().flatten().tolist() != [0, 5] or allowed[-1, 8]:
        raise ValueError("future token entered support")
    a = torch.tensor([0., -7., .025, 4.0], dtype=base.dtype)
    target = (base + a[:, None] * raw + 1.5 * allowed).log_softmax(-1)
    t = Tail(base, target, target.exp(), allowed)
    actual = t.line(raw, labels)
    if max(abs(k) for k in actual["kl"]) > 1e-8 or max(abs(actual["gain"][i] - a[i]) for i in (1, 2, 3)) > .001:
        raise ValueError("missed a known optimum")
    second = torch.randn(4, 9, generator=gen, dtype=base.dtype).log_softmax(1)
    mixed = Tail(base, second, second.exp(), allowed)
    optimum = mixed.line(raw, labels)
    for i in range(4):
        vals = []
        for g in np.linspace(-8, 8, 65):
            lp = mixed.complete(mixed.base + float(g) * raw)
            vals.append(float((second[i].exp() * (second[i] - lp[i])).sum()))
        if optimum["kl"][i] - optimum["kl_gap"][i] > min(vals) + 1e-9:
            raise ValueError("lower bound excludes a feasible gain")
    weights, uniform, reverse = history_routes(base[:, :4].softmax(1))
    for i in range(4):
        torch.testing.assert_close(weights[i, :i].flip(0), reverse[i, :i])
        for route in (weights, uniform, reverse):
            if route[i, i:].count_nonzero() or abs(float(route[i].sum()) - (i > 0)) > 1e-9:
                raise ValueError("noncausal or unnormalized history")


@torch.inference_mode()
def run(args):
    started = perf_counter()
    ref = read(args.reference)
    panel = read(args.panel)
    setup = ref[0]
    if (setup["revision"] != REV or ref[-1]["positions"] != 3584 or setup["reference_sha256"] != digest(args.panel)
            or digest(args.assets / "test.parquet") != setup["wiki_test_sha256"]
            or digest(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("wrong model or reference")
    documents0 = {(r["corpus"], r["i"]): r for r in panel if r["kind"] == "document"}
    reference = {(r["corpus"], r["i"], r["arm"]): r for r in ref if r["kind"] == "arm" and r["arm"].startswith("native")}
    torch.set_num_threads(6)
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    w = model.lm_head.weight.float()
    n = 0
    with args.output.open("x", buffering=1) as file:
        def emit(**fields):
            file.write(json.dumps(fields, allow_nan=False, separators=(",", ":")) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"], wiki_test_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"], reference_sha256=digest(args.reference),
             panel_sha256=digest(args.panel), torch=str(torch.__version__), transformers=transformers.__version__,
             device=torch.musa.get_device_name(), shape=list(w.shape))
        for corpus, i, meta, cpu in documents(args, tokenizer):
            doc = documents0[corpus, i]
            fingerprint = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if doc["meta"] != meta or doc["labels"] != cpu[1:].tolist() or doc["token_sha256"] != fingerprint:
                raise ValueError("changed token sequence or document")
            logits, state, (raw_route, route_err) = native(model, cpu, doc["seed"], args.device)
            base = logits[4]
            teacher = logits[8].log_softmax(1)
            p, q = teacher.exp(), base.softmax(1)
            y = logits[8].argmax(1)
            labels = cpu[1:].to(args.device)
            arms = {}
            for d, values in logits.items():
                name = f"native{d}"
                arm = scores(values.log_softmax(1), teacher, p, labels)
                old = reference[corpus, i, name]
                if arm["chosen"] != old["chosen"] or max(abs(a-b) for f in ("kl", "nll") for a, b in zip(arm[f], old[f])) > 1e-5:
                    raise ValueError(f"native control mismatch at {(corpus, i, d)}")
                arms[name] = arm
            ids = ordered_candidates(base)[1][:, :8]
            pool = earlier_mask(torch.cat((labels[:, None], ids[:, :1]), 1).tolist(), len(w), args.device)
            free0 = torch.zeros_like(pool)
            none = Tail(base, teacher, p, free0)
            free = Tail(base, teacher, p, pool)
            for key, mask in (("actual", earlier_mask(labels[:, None].tolist(), len(w), args.device)),
                              ("past8", earlier_mask(torch.cat((labels[:, None], ids), 1).tolist(), len(w), args.device)),
                              ("current8", torch.zeros_like(pool).scatter_(1, ids, True))):
                arms["lex_" + key] = Tail(base, teacher, p, mask).lexical(y, labels)
            arms["lex_signed"] = free.lexical(y, labels)
            route, uniform, reverse = history_routes(raw_route)
            positive = w.index_select(0, labels)
            soft = positive - q @ w
            hard = positive - w.index_select(0, ids[:, 0])
            true = state[8].float() - state[4].float()
            sources = (("positive", route @ positive), ("hard", route @ hard), ("soft", route @ soft),
                       ("uniform_soft", uniform @ soft), ("reversed_soft", reverse @ soft),
                       ("true_history", route @ true))
            audit = {}
            for name, latent in sources:
                direction = (latent @ w.T).contiguous()
                arms[name] = none.line(direction, labels)
                if name in ("soft", "true_history"):
                    arms["joint_" + name] = free.line(direction, labels)
                if i == 0 and name == "soft":
                    t = len(labels) // 2
                    channels = [0, 137, 2048, 5279]
                    direct = torch.stack([w[labels[j], channels].double().cpu() -
                                          q[j].double().cpu() @ w[:, channels].double().cpu() for j in range(t)])
                    oracle = route[t, :t].double().cpu() @ direct
                    error = float((oracle - latent[t, channels].double().cpu()).abs().max())
                    pick = [0, int(ids[t, 0]), int(y[t]), 65535]
                    dot = latent[t].double().cpu() @ w[pick].double().cpu().T
                    dot_error = float((dot - direction[t, pick].double().cpu()).abs().max())
                    if error > .0001 or dot_error > .001:
                        raise ValueError(f"delayed gradient audit failed {(error, dot_error)}")
                    audit = dict(position=t, channels=channels, source_coordinate_error=error, dot_error=dot_error)
            if i == 0:
                known = none.line(logits[8] - base, labels)
                audit["known_kl_max_abs"] = max(abs(v) for v in known["kl"])
                if audit["known_kl_max_abs"] > 1e-5:
                    raise ValueError("solver missed true logit displacement")
            n += len(labels)
            emit(kind="document", corpus=corpus, i=i, meta=meta, token_sha256=doc["token_sha256"], seed=doc["seed"],
                 coda_route_relative_error=route_err, numerical=audit, arms=arms)
            if file.tell() > 6 * 2**20:
                raise ValueError("raw evidence above budget")
            if i % 4 == 3:
                print(f"{corpus} {i + 1} documents, {perf_counter()-started:.1f}s", flush=True)
        sync(args.device)
        if n != 3584:
            raise ValueError("missing positions")
        emit(kind="complete", positions=n, seconds=perf_counter()-started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "books", "reference", "panel", "output"):
        parser.add_argument(arg, type=Path, nargs="?")
    parser.add_argument("--device", default="musa")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        print("synthetic optimality and strict-history routing verified")
    else:
        run(args)
