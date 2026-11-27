"""Route earlier tokens' completed fourth-pass errors into a frozen late entry."""

import argparse
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
import torch.nn.functional as functional
import transformers

from causal_control import REV, TRAIN_HASH
from delayed_secants import attention_history
from depth_bank_readouts import scores
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from middle_entry import expand, fit, initialize, predict
from midpoint_response import token_digest
from return_head import coda


def prelude(model, ids, seed):
    original = functional.scaled_dot_product_attention
    pairs = []

    def observe(q, k, v, *args, **kwargs):
        pairs.append((q, k))
        return original(q, k, v, *args, **kwargs)

    with patch.object(functional, "scaled_dot_product_attention", observe):
        e, origin, freq = initialize(model, ids, seed, "musa")
    if len(pairs) != 2:
        raise ValueError("unexpected Prelude depth")
    query, keys = pairs[-1]
    logits = (query[0].float() @ keys[0].float().transpose(-2, -1)) / sqrt(keys.shape[-1])
    n = len(ids) - 1
    allowed = torch.ones((n, n), dtype=torch.bool, device=e.device).tril(-1)
    logits = logits.masked_fill(~allowed, -torch.inf)
    logits[:, 0, 0] = 0.
    routes = logits.softmax(-1).masked_fill(~allowed, 0.).transpose(0, 1).cpu().numpy()
    if routes.shape != (n, 55, n) or np.max(np.abs(routes[1:].sum(-1) - 1)) > 2e-6:
        raise ValueError("invalid strictly past head weights")
    return e, origin, freq, routes.astype(np.float64)


def capture(model, row, full):
    ids = torch.tensor(row["tokens"])
    if token_digest(ids) != row["token_sha256"]:
        raise ValueError("archived token ids changed")
    e, origin, freq, routes = prelude(model, ids, row["seed"])
    state, banks = origin, {}
    for depth in range(1, (8 if full else 4) + 1):
        with attention_history() as kv:
            state = step(model, state, e, freq, depth)
        if depth >= 5:
            banks[depth] = kv
        if depth == 4:
            fourth = state
    return e, origin, freq, routes, fourth, state, banks


def reverse_prefix(routes):
    result = routes.copy()
    for t in range(1, len(routes)):
        result[t, :, :t] = routes[t, :, :t][:, ::-1]
    return result


def host(tensor):
    return tensor[0].to(torch.float32).cpu().numpy()


def past_values(fourth, own):
    residual = host(fourth) - host(own)
    stored = torch.from_numpy(residual).to(torch.bfloat16).float().numpy()
    return residual.astype(np.float64), stored.astype(np.float64)


def learn_routes(training, own_weights):
    names = ("heads", "reverse")
    systems = {name: (np.zeros((55, 55)), np.zeros(55)) for name in names}
    for e, origin, fourth, routes in training:
        own = predict(own_weights, "own", origin, e)[1]
        residual, stored = past_values(fourth, own)
        gram, cross = stored @ stored.T, residual @ stored.T
        for name, addresses in zip(names, (routes, reverse_prefix(routes)), strict=True):
            lhs, rhs = systems[name]
            lhs += np.einsum("thi,tki->hk", addresses @ gram, addresses, optimize=True)
            rhs += np.einsum("thi,ti->h", addresses, cross, optimize=True)
    coeff, checks = {}, {}
    for name, (lhs, rhs) in systems.items():
        ridge = .01 * lhs.trace() / len(rhs)
        lhs.flat[::len(rhs) + 1] += ridge
        coeff[name] = np.linalg.solve(lhs, rhs).astype(np.float32)
        error = np.linalg.norm(lhs @ coeff[name] - rhs) / np.linalg.norm(rhs)
        if error > 1e-4:
            raise ValueError("head regression failed")
        checks[name] = dict(relative_normal=float(error), ridge=float(ridge))
    return coeff, checks


def causal_fit(gram, cross, ridge):
    n = len(gram)
    weights = np.zeros_like(gram)
    error = 0.
    for t in range(1, n):
        normal = gram[:t, :t].copy()
        normal.flat[::t + 1] += ridge
        target = cross[t, :t]
        coeff = cho_solve(cho_factor(normal), target)
        weights[t, :t] = coeff
        error = max(error, np.linalg.norm(normal @ coeff - target) / max(np.linalg.norm(target), 1e-12))
    if error > 1e-7:
        raise ValueError("unstable causal projection")
    return weights, float(error)


def entries(origin, e, fourth, eighth, routes, own_weights, coeff):
    own = predict(own_weights, "own", origin, e)[1]
    residual, stored = past_values(fourth, own)
    gram, cross = stored @ stored.T, residual @ stored.T
    shallow = host(e).astype(np.float64)
    shallow /= np.linalg.norm(shallow, axis=-1, keepdims=True)
    shallow_gram = shallow @ shallow.T
    oracle, projection_error = causal_fit(gram, cross, 0.)
    kernel, kernel_error = causal_fit(shallow_gram, shallow_gram, .05)
    n = len(residual)
    uniform = np.tri(n, k=-1) / np.maximum(1, np.arange(n))[:, None]
    addresses = dict(uniform=uniform, heads=coeff["heads"] @ routes,
                     reverse=coeff["reverse"] @ reverse_prefix(routes), kernel=kernel, projection=oracle)
    previous = torch.cat((origin[:, :1], eighth[:, :-1]), dim=1)
    choices = dict(late4=origin, own=own, previous8=previous)
    denom = np.einsum("td,td->t", residual, residual)
    representable = np.einsum("ti,ti->t", oracle, cross) / denom
    for name, weights in addresses.items():
        if np.count_nonzero(np.triu(weights)):
            raise ValueError("transport crosses causal boundary")
        value = torch.from_numpy((weights @ stored).astype(np.float32)).to(own.device)
        choices[name] = (own.float() + value[None]).to(own.dtype)
    choices["native8"] = fourth
    squared_errors = {}
    for name, h in choices.items():
        error = host(fourth) - host(h)
        squared_errors[name] = (np.einsum("td,td->t", error.astype(np.float64), error) / denom).tolist()
    if not np.all((representable >= -1e-7) & (representable <= 1.0000001)):
        raise ValueError("invalid projection energy")
    return choices, dict(relative_squared_error=squared_errors, projection_fraction=representable.tolist(),
                         projection_normal=projection_error, kernel_normal=kernel_error)


def evaluate(model, row, own_weights, coeff, audit):
    e, origin, freq, routes, fourth, eighth, banks = capture(model, row, True)
    choices, checks = entries(origin, e, fourth, eighth, routes, own_weights, coeff)
    with attention_history() as coda_kv:
        teacher = coda(model, eighth, freq)[0]
    names = list(choices)
    h = torch.cat(list(choices.values()))
    embed = e.expand_as(h).contiguous()
    audits = [] if audit else None
    for depth in range(5, 9):
        with attention_history(expand(banks[depth], len(names)), audits if depth == 5 else None):
            h = step(model, h, embed, freq, depth)
    with attention_history(expand(coda_kv, len(names)), audits):
        logits = coda(model, h, freq)
    if not torch.equal(logits[names.index("native8")], teacher):
        raise ValueError("native eight-step logits do not replay")
    labels = torch.tensor(row["tokens"][1:], device=e.device)
    logp = teacher.log_softmax(-1)
    quality = {name: scores(logits[i], logp, labels) for i, name in enumerate(names)}
    for name in ("late4", "native8"):
        if quality[name]["chosen"] != row["native"][name]["chosen"]:
            raise ValueError("archived choices do not replay")
        for key in ("kl", "nll"):
            if np.max(np.abs(np.subtract(quality[name][key], row["native"][name][key]))) > 2e-5:
                raise ValueError("archived distributions do not replay")
    checks["attention"] = audits or []
    return quality, checks


@torch.inference_mode()
def run(args):
    start = perf_counter()
    reference = read(args.reference)
    setup = reference[0]
    docs = [r for r in reference if r["kind"] == "document"]
    if (setup["revision"] != REV or setup["train_sha256"] != TRAIN_HASH
            or setup["test_sha256"] != digest(args.assets / "test.parquet")
            or setup["pg19_sha256"] != digest(args.books)
            or [r["corpus"] for r in docs] != ["train"] * 16 + ["wiki_test"] * 8 + ["pg19"] * 8
            or reference[-1]["kind"] != "complete"):
        raise ValueError("unexpected corpus, model or split")
    model, _ = load_model(args.assets / "huginn", "musa")
    with args.output.open("x", buffering=1) as out:
        def emit(**data):
            out.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"], train_sha256=TRAIN_HASH,
             test_sha256=setup["test_sha256"], pg19_sha256=setup["pg19_sha256"],
             protocol_sha256=digest(args.protocol), reference_sha256=digest(args.reference),
             script_sha256=digest(Path(__file__)), torch=str(torch.__version__),
             transformers=transformers.__version__, device=torch.musa.get_device_name())
        training = []
        for row in docs[:16]:
            e, origin, _, routes, fourth, _, _ = capture(model, row, False)
            training.append((e, origin, fourth, routes))
        packed, meta = fit([dict(e=host(e), origin=host(o), fourth=host(h)) for e, o, h, _ in training],
                           [("own", "origin", "fourth", ("origin", "e"), 166000)])
        own_weights = {k: torch.from_numpy(v).float().to("musa") for k, v in packed.items()}
        coeff, check = learn_routes(training, own_weights)
        del training
        with args.weights.open("xb") as file:
            np.savez_compressed(file, **packed, **coeff)
        emit(kind="calibration", info=meta, routes=check, weights_sha256=digest(args.weights),
             training_documents=[r["token_sha256"] for r in docs[:16]])
        for row in docs[16:]:
            quality, checks = evaluate(model, row, own_weights, coeff, row["i"] == 0)
            emit(kind="document", index=row["index"], corpus=row["corpus"], i=row["i"], seed=row["seed"],
                 token_sha256=row["token_sha256"], metrics=quality, checks=checks)
        sync("musa")
        if out.tell() + args.weights.stat().st_size > 5 * 2**20:
            raise ValueError("archive budget exceeded")
        emit(kind="complete", documents=16, positions=1024, seconds=perf_counter() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "books", "reference", "protocol", "weights", "output"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
