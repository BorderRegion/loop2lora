"""Predict useful entry corrections from shallow observations with a finite kernel dictionary."""

import argparse
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
import torch.nn.functional as F

from delayed_secants import attention_history
from depth_bank_readouts import scores
from history_output_adjoint import gradient_at, suffix
from history_state_transport import causal_fit, host, past_values
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from middle_entry import initialize, predict
from midpoint_response import token_digest
from return_head import coda


SENSORS = ("prelude", "fresh", "self")
SCALES = (0., .25, .5, 1.)


def normalize(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)


def measure(model, origin, e, freq, historical):
    core = model.transformer
    first = core.core_block[0]
    x = core.adapter(torch.cat((origin, e), -1))
    first_idx = torch.tensor(len(core.prelude)+3*len(core.core_block))
    past_k, past_v = historical
    audit = {}
    def attend(q, k, v, *args, **kwargs):
        idx = torch.arange(q.shape[-2], device=q.device)
        allowed = idx[:, None] >= idx[None, :]
        dots = q.float() @ past_k.float().transpose(-2, -1)
        dots[..., idx, idx] = (q.float()*k.float()).sum(-1)
        probs = (dots / sqrt(q.shape[-1])).masked_fill(~allowed, -torch.inf).softmax(-1)
        own = probs[..., idx, idx].unsqueeze(-1)
        past = probs.masked_fill(torch.eye(len(idx), dtype=torch.bool, device=q.device), 0.)
        out = past @ past_v.float() + own * v.float()
        t = min(37, len(idx)-1)
        keys = torch.cat((past_k[0, 0, :t], k[0, 0, t:t+1])).double().cpu()
        values = torch.cat((past_v[0, 0, :t], v[0, 0, t:t+1])).double().cpu()
        check = (keys @ q[0, 0, t].cpu().double() / sqrt(q.shape[-1])).softmax(0) @ values
        audit["direct_relative"] = float((out[0, 0, t].cpu().double()-check).norm()/check.norm())
        return out.to(v.dtype)
    features = {}
    for name, fn in (("fresh", attend), ("self", lambda q,k,v,*a,**kw: v)):
        with patch.object(F, "scaled_dot_product_attention", fn):
            features[name] = first.norm_2(x+first.attn(first.norm_1(x), freq, first_idx, None, None))
    if not torch.equal(features["fresh"][:, 0], features["self"][:, 0]) or audit["direct_relative"] > 1e-5:
        raise ValueError("causal attention sensor failed its direct check")
    size = 2*sum(t.numel() for t in (core.adapter.weight, first.attn.Wqkv.weight, first.attn.proj.weight))
    if size != 334540800:
        raise ValueError("sensor matrix price changed")
    return features, audit


def capture(model, row, ws):
    ids = torch.tensor(row["tokens"])
    if token_digest(ids) != row["token_sha256"] or model.config.test_time_noise > 0:
        raise ValueError("token stream or deterministic adapter assumption changed")
    e, origin, freq = initialize(model, ids, row["seed"], "musa")
    own = predict(ws, "own", origin, e)[1]
    banks, h = {}, origin
    for d in range(1, 9):
        with attention_history() as kv:
            h = step(model, h, e, freq, d)
        if d == 4:
            fourth = h
            sensors, audit = measure(model, origin, e, freq, kv[0])
        if d >= 5:
            banks[d] = kv
    sensors["prelude"] = e
    with attention_history() as coda_kv:
        teacher = coda(model, h, freq)[0].log_softmax(-1)
    return own, fourth, freq, banks, coda_kv, teacher, sensors, audit


def design(sensors):
    return {name: normalize(host(v)).astype(np.float16) for name, v in sensors.items()}


def kernel(x, y, name):
    def gram(s):
        return x[s].astype(np.float32) @ y[s].astype(np.float32).T
    sim = gram("prelude")
    if name != "prelude":
        sim = (sim+gram(name))*.5
    return np.exp(sim-1.).astype(np.float64)


def calibrate(model, docs, ws):
    examples, gradients, corrections, radii = [], [], [], []
    for row in docs:
        with torch.no_grad():
            own, fourth, freq, banks, cache, lp, sensors, _ = capture(model, row, ws)
            examples.append(design(sensors))
            residual, values = past_values(fourth, own)
            project, _ = causal_fit(values@values.T, residual@values.T, 0.)
            radii.append(np.linalg.norm(project@values, axis=-1))
            corrections.append(residual)
        b, _ = gradient_at(model, own, sensors["prelude"], freq, banks, cache, lp, False)
        gradients.append(normalize(b))
    radius = np.median(radii, axis=0).astype(np.float32)
    x = {s: np.concatenate([r[s] for r in examples]) for s in SENSORS}
    y = np.concatenate((np.concatenate(gradients), np.concatenate(corrections)), axis=1)
    banks, audit = {}, {}
    for s in SENSORS:
        gram = kernel(x, x, s)
        gram = (gram+gram.T)*.5
        gram.flat[::len(gram)+1] += .1
        w = cho_solve(cho_factor(gram), y)
        fitted = w.astype(np.float16)
        deployed_rel = np.linalg.norm(gram@fitted.astype(np.float64)-y, axis=0)
        deployed_rel /= np.maximum(np.linalg.norm(y, axis=0), 1e-20)
        if not np.isfinite(fitted).all() or not np.isfinite(deployed_rel).all():
            raise ValueError("nonfinite deployed kernel coefficients or normal equations")
        banks[s] = np.split(fitted, 2, axis=1)
        audit[s] = dict(max_stored_normal=float(deployed_rel.max()),
                        inputs_sha256=sha256(x[s].tobytes()).hexdigest(),
                        target_bank_sha256=[sha256(v.tobytes()).hexdigest() for v in banks[s]])
    return x, banks, radius, audit


def choices(own, sensors, stored, x, banks, radius):
    new = design(sensors)
    g = stored @ stored.T
    signs = np.random.default_rng(167000).choice([-1., 1.], size=stored.shape[-1])
    candidates = dict(own=own, first_attention=sensors["fresh"], first_self=sensors["self"])
    for sensor in SENSORS:
        k = kernel(new, x, sensor).astype(np.float32)
        b, estimated = [k@a.astype(np.float32) for a in banks[sensor]]
        directions = dict(state=estimated)
        for tag, change in (("past", 1.), ("sign", signs)):
            v = stored*change
            coeff, _ = causal_fit(g, b.astype(np.float64)@v.T, 0.)
            directions[tag] = normalize(coeff@v)*radius[:, None]
        for target, delta in directions.items():
            vec = torch.from_numpy(delta.astype(np.float32)).to(own.device)[None]
            for scale in SCALES[1:]:
                candidates[f"{sensor}_{target}_{scale}"] = (own.float()+scale*vec).to(own.dtype)
    return candidates


def run(args):
    begin = perf_counter()
    ref = read(args.reference)
    prev = read(args.previous)
    adj = json.loads(args.adjoint.read_text())
    if (prev[1]["weights_sha256"] != digest(args.weights) or prev[0]["reference_sha256"] != digest(args.reference)
            or adj["hashes"]["reference"] != digest(args.reference) or min(
                adj["equal_kl_ratios"][d]["past"] for d in adj["domains"]) < 1.15):
        raise ValueError("prior gate or input changed")
    docs = [r for r in ref if r["kind"] == "document"]
    previous = {r["index"]: r for r in prev if r["kind"] == "document"}
    model, _ = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    with np.load(args.weights, allow_pickle=False) as f:
        ws = {k: torch.from_numpy(f[k]).float().to("musa") for k in f.files if k.startswith("own_")}
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
        emit(kind="setup", revision=ref[0]["revision"], wiki_revision=ref[0]["wiki_revision"],
             hashes={k:digest(getattr(args,k)) for k in ("reference","previous","adjoint","weights","protocol")},
             script_sha256=digest(Path(__file__)), device=torch.musa.get_device_name(), torch=str(torch.__version__))
        x, banks, radius, check = calibrate(model, docs[:12], ws)
        emit(kind="calibration", docs=[r["token_sha256"] for r in docs[:12]], checks=check,
             radius=radius.tolist(), input_bytes_per_modality=x["prelude"].nbytes,
             target_bank_bytes=banks["prelude"][0].nbytes, physical_matrix_bytes=334540800)
        with torch.no_grad():
            for row in docs[12:]:
                own, fourth, freq, kv, coda_kv, lp, sensors, audit = capture(model, row, ws)
                # Every row of every online correction uses only earlier completed state errors.
                _, stored = past_values(fourth, own)
                candidates = choices(own, sensors, stored, x, banks, radius)
                candidates["given4"] = fourth
                names = list(candidates)
                metrics = {}
                labels = torch.tensor(row["tokens"][1:], device=own.device)
                for start in range(0, len(names), 8):
                    part = names[start:start+8]
                    logits = suffix(model, torch.cat([candidates[n] for n in part]), sensors["prelude"], freq, kv, coda_kv)
                    for i, n in enumerate(part):
                        metrics[n] = scores(logits[i], lp, labels)
                for metric in ("kl","nll","chosen"):
                    if not np.allclose(metrics["given4"][metric], row["native"]["native8"][metric], rtol=0, atol=2e-5):
                        raise ValueError("native control failed")
                    if row["index"] in previous and not np.allclose(metrics["own"][metric],
                            previous[row["index"]]["metrics"]["own"][metric], rtol=0, atol=2e-5):
                        raise ValueError("self calibration control failed")
                emit(kind="document", index=row["index"], corpus=row["corpus"], token_sha256=row["token_sha256"],
                     seed=row["seed"], audit=audit, scores=metrics)
        sync("musa")
        if file.tell() > 6*2**20:
            raise ValueError("evidence limit exceeded")
        emit(kind="complete", training=768, validation=256, held=1024, seconds=perf_counter()-begin)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("assets","reference","previous","adjoint","weights","protocol","output"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
