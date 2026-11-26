"""Transport a freshly observed fifth-pass discrepancy using completed sixth-pass history."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from logit_direction import digest, read

WINDOW = 16
RIDGE = 0.05


def past_weights(gram, cross, ridge=RIDGE, reverse=False):
    """Fit each row on its strictly earlier local window, including at startup."""
    n = len(gram)
    weights = np.zeros((n, n), dtype=np.float64)
    for t in range(1, n):
        past = slice(max(0, t - WINDOW), t)
        block = gram[past, past].astype(np.float64)
        rhs = cross[t, past].astype(np.float64)
        if ridge == 0:
            coeff = np.linalg.pinv(block, rcond=1e-7, hermitian=True) @ rhs
        else:
            block.flat[::len(block) + 1] += ridge
            coeff = np.linalg.solve(block, rhs)
        weights[t, past] = coeff[::-1] if reverse else coeff
    return weights


class Secants:
    def __init__(self, inputs, outputs, projection=False):
        dtype = torch.float64 if projection else torch.float32
        # FP64 projection on CPU also avoids relying on a device-specific eigensolver.
        self.device = inputs.device
        vector = inputs[0].to(dtype)
        if projection:
            vector = vector.cpu()
        scale = torch.linalg.vector_norm(vector, dim=1, keepdim=True).clamp_min(1e-12)
        self.unit = vector / scale
        self.value = outputs[0].to(self.unit) / scale
        self.gram = (self.unit @ self.unit.T).cpu().numpy()
        self.ridge = 0 if projection else RIDGE

    def apply(self, query, reverse=False):
        cross = (query[0].to(self.unit) @ self.unit.T).cpu().numpy()
        weights = past_weights(self.gram, cross, self.ridge, reverse)
        coeff = torch.from_numpy(weights).to(self.unit)
        return (coeff @ self.value)[None].to(self.device, torch.float32)


def diagonal_read(q, k, v, history, audits=None, native=None):
    """Every query sees the exact historical keys and values plus its own private row."""
    past_k, past_v = history
    n = q.shape[-2]
    scores = (q.float() @ past_k.float().transpose(-2, -1)) / sqrt(q.shape[-1])
    idx = torch.arange(n, device=q.device)
    future = idx[None, :] > idx[:, None]
    scores = scores.masked_fill(future, -torch.inf)
    old_prob = scores.softmax(-1)
    scores[..., idx, idx] += (q.float() * (k.float() - past_k.float())).sum(-1) / sqrt(q.shape[-1])
    new_prob = scores.softmax(-1)
    own_prob = new_prob[..., idx, idx].unsqueeze(-1)
    correction = (new_prob - old_prob) @ past_v.float() + own_prob * (v.float() - past_v.float())
    # Carry the pinned backend's actual summation path through the substitution.
    # When the private row equals the native row this adjustment is identically zero.
    sdpa = F.scaled_dot_product_attention if native is None else native
    old_value = sdpa(q, past_k, past_v, is_causal=True, dropout_p=0.)
    result = old_value.float() + correction
    if audits is not None:
        for t in (0, min(41, n - 1)):
            head = min(3, q.shape[1] - 1)
            key = torch.cat((past_k[0, head, :t], k[0, head, t:t + 1])).cpu().double()
            value = torch.cat((past_v[0, head, :t], v[0, head, t:t + 1])).cpu().double()
            query = q[0, head, t].cpu().double()
            direct = (key @ query / sqrt(len(query))).softmax(0) @ value
            original_keys = past_k[0, head, :t+1].cpu().double()
            original_values = past_v[0, head, :t+1].cpu().double()
            old_direct = (original_keys @ query / sqrt(len(query))).softmax(0) @ original_values
            denominator = direct.norm().clamp_min(1e-9)
            delta_error = (correction[0, head, t].cpu().double() - (direct-old_direct)).norm() / denominator
            full_error = (result.to(q.dtype)[0, head, t].cpu().double() - direct).norm() / denominator
            audits.append(dict(delta=float(delta_error), output=float(full_error)))
            if delta_error > 2e-5 or full_error > .02:
                raise ValueError(f"explicit prefix differs: change {delta_error}, output {full_error}")
    return result.to(q.dtype)


@contextmanager
def attention_history(saved=None, audits=None):
    original = F.scaled_dot_product_attention
    pairs = []

    def intercept(q, k, v, *args, **kwargs):
        i = len(pairs)
        pairs.append((k, v))
        if saved is None:
            return original(q, k, v, *args, **kwargs)
        return diagonal_read(q, k, v, saved[i], audits, original)

    with patch.object(F, "scaled_dot_product_attention", intercept):
        yield pairs
    if saved is not None and len(pairs) != len(saved):
        raise ValueError("attention history has a different number of physical layers")


@dataclass
class Stage:
    source: torch.Tensor
    value: torch.Tensor


def measure_core(model, h, e, freq, depth, history=None, audits=None):
    from huginn_runtime import step

    stages = []

    def capture(_module, args, value):
        stages.append(Stage(args[0], value))

    with ExitStack() as stack:
        for block in model.transformer.core_block:
            for module in (block.attn, block.mlp):
                stack.enter_context(module.register_forward_hook(capture))
        kv = stack.enter_context(attention_history(history, audits))
        state = step(model, h, e, freq, depth)
    if len(stages) != 2 * len(kv):
        raise ValueError("incomplete per-sublayer measurements")
    return state, stages, kv


def replay(model, injected, stages, maps=None, reverse=False):
    h = injected

    def response(index, source):
        stage = stages[index]
        if maps is None:
            return stage.value
        delta = maps[index].apply(source.float() - stage.source.float(), reverse)
        return (stage.value.float() + delta).to(h.dtype)

    for i, block in enumerate(model.transformer.core_block):
        a = response(2 * i, block.norm_1(h))
        h = block.norm_2(h + a)
        f = response(2 * i + 1, block.norm_3(h))
        h = block.norm_4(h + f)
    return h


def check():
    rng = np.random.default_rng(142)
    n, d = 22, 9
    inputs = rng.normal(size=(n, d))
    outputs = rng.normal(size=(n, 6))
    queries = rng.normal(size=(n, d))
    norm = np.linalg.norm(inputs, axis=1, keepdims=True)
    u, v = inputs / norm, outputs / norm
    tensor = lambda a: torch.tensor(a[None], dtype=torch.float64)
    maps = Secants(tensor(inputs), tensor(outputs))
    for reverse in (False, True):
        got = maps.apply(tensor(queries), reverse)[0].numpy()
        for t in range(n):
            source = list(range(max(0, t - WINDOW), t))
            archive = v[source[::-1] if reverse else source]
            # Independent feature-space ridge equivalent to the smaller Gram solve.
            coeff = np.linalg.solve(u[source].T @ u[source] + RIDGE * np.eye(d), queries[t])
            direct = coeff @ u[source].T @ archive
            if not np.allclose(got[t], direct, atol=2e-5, rtol=2e-5):
                raise ValueError("strictly past ridge regression differs")
    changed = inputs.copy()
    changed[15:] += 99
    other = Secants(tensor(changed), tensor(outputs)).apply(tensor(queries))[0]
    if not torch.equal(other[:16], maps.apply(tensor(queries))[0, :16]):
        raise ValueError("future observations changed an earlier result")
    projections = Secants(tensor(outputs), tensor(outputs), True).apply(tensor(outputs))[0].numpy()
    for t in range(1, n):
        archive = outputs[max(0, t - WINDOW):t]
        direct = np.linalg.lstsq(archive.T, outputs[t], rcond=1e-7)[0] @ archive
        if not np.allclose(projections[t], direct, atol=2e-6):
            raise ValueError("past residual projection differs from least squares")
    shape = (1, 5, 8, 12)
    q, k, v, hk, hv = [torch.tensor(rng.normal(size=shape), dtype=torch.float32) for _ in range(5)]
    result = diagonal_read(q, k, v, (hk, hv), [])
    for t in range(shape[2]):
        keys = torch.cat((hk[:, :, :t], k[:, :, t:t + 1]), 2)
        values = torch.cat((hv[:, :, :t], v[:, :, t:t + 1]), 2)
        direct = F.scaled_dot_product_attention(q[:, :, t:t + 1], keys, values)
        if not torch.allclose(result[:, :, t:t + 1], direct, atol=3e-6):
            raise ValueError("single-query attention control failed")
    print("causal ridge, rank-deficient projection and current-row attention checked", flush=True)


def run(args):
    from candidate_margins import documents
    from causal_control import REV
    from distributed_refresh import arm_result, verify_arm
    from huginn_runtime import initial, load_model, step, sync
    from return_head import coda
    import transformers

    start = perf_counter()
    torch.set_num_threads(4)
    previous = read(args.reference)
    setup = previous[0]
    if (previous[-1]["kind"] != "complete" or setup["revision"] != REV
            or setup["wiki_test_sha256"] != digest(args.assets / "test.parquet")
            or setup["pg19_panel_sha256"] != digest(args.books)):
        raise ValueError("panel or checkpoint differs")
    docs = {(r["corpus"], r["i"]): r for r in previous if r["kind"] == "document"}
    native = {(r["corpus"], r["i"], r["arm"]): r for r in previous
              if r["kind"] == "arm" and r["arm"].startswith("native")}
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    if model.config.test_time_noise or len(model.transformer.core_block) != 4:
        raise ValueError("the tested schedule needs the pinned deterministic four-block core")
    count = 0
    with torch.inference_mode(), args.output.open("x", buffering=1) as file:
        def emit(**fields):
            file.write(json.dumps(fields, separators=(",", ":"), allow_nan=False) + "\n")

        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"],
             reference_sha256=digest(args.reference), wiki_test_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"], device=torch.musa.get_device_name(),
             torch=str(torch.__version__), transformers=transformers.__version__, window=WINDOW,
             ridge=RIDGE, protocol_sha256=digest(args.protocol))
        for corpus, i, meta, cpu in documents(args, tokenizer):
            doc = docs[corpus, i]
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            labels = cpu[1:].to(args.device)
            if token_hash != doc["token_sha256"] or labels.tolist() != doc["labels"]:
                raise ValueError("test sequence differs")
            idx = torch.arange(len(labels), device=args.device)
            freq = model.freqs_cis.index_select(1, idx)
            e, _ = model.embed_inputs(cpu[None, :-1].to(args.device), position_ids=idx)
            h = initial(model, e, doc["seed"])
            for depth in range(1, 5):
                h = step(model, h, e, freq, depth)
            h4 = h
            h5, fifth, _ = measure_core(model, h4, e, freq, 5)
            h6, exact, kv = measure_core(model, h5, e, freq, 6)
            with attention_history() as coda_kv:
                logits6 = coda(model, h6, freq)[0]
            h7 = step(model, h6, e, freq, 7)
            h8 = step(model, h7, e, freq, 8)
            logits8 = coda(model, h8, freq)[0]
            teacher = logits8.log_softmax(-1)
            p = teacher.exp()
            teacher6 = logits6.log_softmax(-1)
            p6 = teacher6.exp()
            pair = torch.tensor(doc["pair"], device=args.device)

            def event(**fields):
                emit(corpus=corpus, i=i, **fields)

            def evaluate(name, logits):
                scores = arm_result(logits, teacher, p, pair, labels)
                if name.startswith("native"):
                    verify_arm(scores, native[corpus, i, name], (corpus, i, name))
                d6 = (p6 * (teacher6 - logits.log_softmax(-1))).sum(-1)
                event(kind="arm", arm=name, **scores, kl6=d6.tolist())
                return scores

            event(kind="document", meta=meta, seed=doc["seed"], labels=labels.tolist(),
                  token_sha256=token_hash, pair=doc["pair"])
            for depth, logits in ((4, coda(model, h4, freq)[0]), (5, coda(model, h5, freq)[0]),
                                  (6, logits6), (8, logits8)):
                evaluate(f"native{depth}", logits)
            audits = [] if i == 0 else None
            guessed, provisional, _ = measure_core(model, h4, e, freq, 6, kv, audits)
            identical, _, _ = measure_core(model, h5, e, freq, 6, kv)
            if not torch.equal(identical, h6):
                raise ValueError("a zero attention perturbation changed the sixth-pass state")
            injection = model.transformer.adapter(torch.cat((h5, e), dim=-1))
            fresh = replay(model, injection, provisional)
            if not torch.equal(replay(model, injection, exact), h6):
                raise ValueError("replaying exact branch outputs differs from the native state")
            residual = h6.float() - fresh.float()
            step_delta = h5.float() - h4.float()
            terminal = Secants(step_delta, residual).apply(step_delta)
            best_span = Secants(residual, residual, True).apply(residual)
            maps = [Secants(real.source.float() - guess.source.float(),
                            real.value.float() - guess.value.float()) for real, guess in zip(exact, provisional, strict=True)]
            corrected = replay(model, injection, provisional, maps)
            backwards = replay(model, injection, provisional, maps, reverse=True)
            sources = {"same_input": identical, "fifth_deep_history": h5, "provisional": guessed,
                       "identity": (guessed.float() + step_delta).to(h5.dtype),
                       "fifth_replay": replay(model, injection, fifth), "fresh_replay": fresh,
                       "terminal": (fresh.float() + terminal).to(h5.dtype), "sub_layers": corrected,
                       "reversed": backwards, "past_projection": (fresh.float() + best_span).to(h5.dtype)}
            for parity, name in enumerate(("priv_attention", "priv_ffn")):
                mixed = [real if j % 2 == parity else guess
                         for j, (real, guess) in enumerate(zip(exact, provisional, strict=True))]
                sources[name] = replay(model, injection, mixed)
            for name, state in sources.items():
                with attention_history(coda_kv, audits if name == "fresh_replay" else None):
                    result = coda(model, state, freq)[0]
                if name == "same_input" and not torch.equal(result, logits6):
                    raise ValueError("unchanged inputs must reproduce every native sixth-pass score")
                values = evaluate(name, result)
                if name == "same_input":
                    baseline = native[corpus, i, "native6"]
                    agreement = np.mean(np.asarray(values["chosen"]) == baseline["chosen"])
                    if abs(np.mean(values["kl"]) - np.mean(baseline["kl"])) > 0.004 or agreement < 0.96:
                        raise ValueError("numerical diagonal control departed from the native sixth pass")
            def energy(x):
                return x[0].float().square().sum(-1).tolist()
            event(kind="diagnostic", hidden_error=energy(residual), movement=energy(step_delta),
                  projected=energy(best_span), terminal_error=energy(residual-terminal),
                  branch_error=energy(h6.float()-corrected.float()), independent_attention_errors=audits)
            count += len(labels)
            if i == 0:
                print(corpus, "first document verified", round(perf_counter() - start, 1), flush=True)
        sync(args.device)
        if count != 3584 or file.tell() > 8 * 2**20:
            raise ValueError("incomplete or oversized evidence")
        emit(kind="complete", positions=count, seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "books", "reference", "protocol", "output"):
        parser.add_argument(arg, type=Path, nargs="?")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--device", default="musa")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        run(args)
