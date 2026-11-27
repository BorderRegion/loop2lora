"""Measure output sensitivity in the space of earlier completed states."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from delayed_secants import attention_history
from depth_bank_readouts import scores
from history_state_transport import capture, causal_fit, host, past_values
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from middle_entry import expand, predict
from midpoint_response_fit import RIDGE
from return_head import coda


def audit_calibration(model, docs, packed):
    data = {key: [] for key in ("e", "origin", "fourth")}
    for row in docs:
        e, origin, _, _, fourth, _, _ = capture(model, row, False)
        for name, vec in (("e", e), ("origin", origin), ("fourth", fourth)):
            data[name].append(host(vec))
    data = {k: np.concatenate(v) for k, v in data.items()}
    w = {k[4:]: v.astype(np.float64) for k, v in packed.items() if k.startswith("own_")}
    n, d = data["e"].shape
    cols, channels, axes = [0, 317, 681, n-1], np.linspace(0, d-1, 11, dtype=int), [0, 2, 6, 11, 18, 24, 31]
    direct = np.zeros((n, len(cols)))
    gram = direct.copy()
    prediction = np.zeros((n, len(axes)))
    y = data["fourth"].astype(np.float64) - data["origin"] - w["bias"]
    sampled = []
    for i, key in enumerate(("origin", "e")):
        x = data[key]
        centered = x - x.mean(0, dtype=np.float64).astype(np.float32)
        scaled = centered / np.sqrt(np.einsum("nd,nd->d", centered, centered)/n).clip(1e-5)
        gram += (scaled @ scaled[cols].T) / (2*d)
        precise = scaled.astype(np.float64)
        direct += np.einsum("nd,jd->nj", precise, precise[cols], optimize=False) / (2*d)
        deployed = (x.astype(np.float64) - w["mean"][i]) / w["scale"][i]
        y -= deployed * w["gain"][i]
        sampled.append(deployed[:, channels])
        prediction += np.einsum("nd,dk->nk", deployed, w["weights"][i][:, axes], optimize=False)
    target = np.einsum("nd,dk->nk", y, w["basis"][:, axes], optimize=False)
    primal = []
    for i, sub in enumerate(sampled):
        rhs = sub.T @ target
        lhs = sub.T @ prediction + 2*d*RIDGE*w["weights"][i][channels][:, axes]
        primal.append(float(np.linalg.norm(lhs-rhs) / np.linalg.norm(rhs)))
    gram_error = float(np.linalg.norm(gram-direct)/np.linalg.norm(direct))
    if not np.isfinite([gram_error, *primal]).all() or gram_error > .001 or max(primal) > .003:
        raise ValueError("independent Gram or stored primal equations failed")
    return dict(columns=cols, channels=channels.tolist(), axes=axes, gram_relative=gram_error, stored_primal=primal)


def suffix(model, h, e, freq, banks, coda_kv):
    width = len(h)
    embed = e.expand_as(h).contiguous()
    for depth in range(5, 9):
        with attention_history(expand(banks[depth], width)):
            h = step(model, h, embed, freq, depth)
    with attention_history(expand(coda_kv, width)):
        return coda(model, h, freq)


def gradient_at(model, own, e, freq, banks, coda_kv, logp, audit):
    entry = own.detach().float().requires_grad_()
    pred = suffix(model, entry.to(own.dtype), e, freq, banks, coda_kv)[0].log_softmax(-1)
    loss = (logp.exp()*(logp-pred)).sum(-1)
    if audit:
        one = torch.autograd.grad(loss[37], entry, retain_graph=True)[0].detach()
    negative = -torch.autograd.grad(loss.sum(), entry)[0].detach()
    check = {}
    if audit:
        solo = one[:, 37].clone()
        one[:, 37].zero_()
        outside = float(one.abs().max())
        relative = float((negative[:, 37]+solo).norm() / solo.norm())
        if outside != 0 or relative > .001:
            raise ValueError(f"past is not fixed for the derivative: {outside}, {relative}")
        check = dict(single_row=37, outside_max=outside, relative_to_summed=relative)
    return host(negative).astype(np.float64), check


def measurements(g, residual, stored, sign):
    gram = stored @ stored.T
    def projection(y):
        alpha, error = causal_fit(gram, y @ stored.T, 0.)
        return alpha @ stored, error
    actual, err1 = projection(residual)
    pb, err2 = projection(g)
    flipped, err3 = projection(g*sign)
    flipped *= sign
    norm = lambda x: np.linalg.norm(x, axis=1)
    magnitude, radius = norm(g), norm(actual)
    if np.min(magnitude) <= 0:
        raise ValueError("undefined sensitivity")
    geometry = dict(radius=radius.tolist(), sensitivity=magnitude.tolist())
    vectors = dict(euclidean=actual, complement_only=residual-actual)
    for name, direction in (("past", pb), ("sign", flipped), ("outside", g-pb), ("full", g)):
        size = norm(direction)
        delta = direction * (radius / np.maximum(size, 1e-30))[:, None]
        vectors[name] = delta
        geometry[name] = (size/magnitude)**2
        predicted = np.einsum("td,td->t", g, delta)
        if not np.allclose(predicted, radius*size, rtol=1e-8, atol=1e-10):
            raise ValueError("direction does not attain its stated linear bound")
    pythagoras = np.max(np.abs(geometry["past"]+geometry["outside"]-1.))
    if pythagoras > 1e-8 or np.count_nonzero(pb[0]) or np.count_nonzero(actual[0]):
        raise ValueError("visibility or orthogonality changed")
    for key in ("past", "sign", "outside", "full"):
        geometry[key] = geometry[key].tolist()
    geometry.update(normal=max(err1, err2, err3), pythagoras=float(pythagoras))
    return vectors, geometry


def evaluate(model, row, ws, old, audit):
    with torch.no_grad():
        e, origin, freq, _, fourth, eighth, banks = capture(model, row, True)
        own = predict(ws, "own", origin, e)[1]
        with attention_history() as coda_kv:
            logp = coda(model, eighth, freq)[0].log_softmax(-1)
    gradient, grad_check = gradient_at(model, own, e, freq, banks, coda_kv, logp, audit)
    with torch.no_grad():
        residual, stored = past_values(fourth, own)
        signs = np.random.default_rng(167000).choice([-1., 1.], size=gradient.shape[1])
        vectors, geometry = measurements(gradient, residual, stored, signs)
        labels = torch.tensor(row["tokens"][1:], device=own.device)
        choices = {"own": own, "given4": fourth}
        for name, values in vectors.items():
            value = torch.from_numpy(values.astype(np.float32)).to(own.device)[None]
            for scale in ((1.,) if name in ("euclidean", "complement_only") else (.25, .5, 1.)):
                key = name if name in ("euclidean", "complement_only") else name + "_" + str(scale)
                choices[key] = (own.float()+scale*value).to(own.dtype)
        keys = list(choices)
        quality = {}
        for start in range(0, len(keys), 8):
            part = keys[start:start+8]
            logits = suffix(model, torch.cat([choices[k] for k in part]), e, freq, banks, coda_kv)
            for i, key in enumerate(part):
                quality[key] = scores(logits[i], logp, labels)
        for here, prior in (("own", "own"), ("given4", "native8"), ("euclidean", "projection")):
            for k in ("kl", "nll", "chosen"):
                if not np.allclose(quality[here][k], old["metrics"][prior][k], rtol=0, atol=2e-5):
                    raise ValueError("previous entry failed to replay")
    return quality, geometry, grad_check


def run(args):
    begin = perf_counter()
    ref, prev = read(args.reference), read(args.previous)
    if (prev[0]["reference_sha256"] != digest(args.reference) or prev[1]["weights_sha256"] != digest(args.weights)
            or ref[0]["test_sha256"] != digest(args.assets / "test.parquet") or prev[-1]["kind"] != "complete"):
        raise ValueError("reference or transport data changed")
    docs = [r for r in ref if r["kind"] == "document"]
    previous = {r["index"]: r for r in prev if r["kind"] == "document"}
    model, _ = load_model(args.assets / "huginn", "musa")
    model.requires_grad_(False)
    with np.load(args.weights, allow_pickle=False) as f:
        packed = {k: f[k] for k in f.files if k.startswith("own_")}
    weights = {k: torch.from_numpy(v).float().to("musa") for k,v in packed.items()}
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=ref[0]["revision"], wiki_revision=ref[0]["wiki_revision"],
             protocol_sha256=digest(args.protocol), reference_sha256=digest(args.reference),
             previous_sha256=digest(args.previous), weights_sha256=digest(args.weights),
             script_sha256=digest(Path(__file__)), device=torch.musa.get_device_name(), torch=str(torch.__version__))
        with torch.no_grad():
            emit(kind="numerics", **audit_calibration(model, docs[:16], packed))
        for row in docs[16:]:
            old = previous[row["index"]]
            if old["token_sha256"] != row["token_sha256"] or old["seed"] != row["seed"]:
                raise ValueError("panel changed")
            quality, geo, check = evaluate(model, row, weights, old, row["i"] == 0)
            emit(kind="document", i=row["i"], index=row["index"], corpus=row["corpus"], token_sha256=row["token_sha256"],
                 seed=row["seed"], quality=quality, geometry=geo, gradient_check=check)
        sync("musa")
        if file.tell() > 5*2**20:
            raise ValueError("evidence budget exceeded")
        emit(kind="complete", positions=1024, seconds=perf_counter()-begin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "reference", "previous", "weights", "protocol", "output"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
