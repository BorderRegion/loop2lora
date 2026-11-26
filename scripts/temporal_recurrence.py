"""Identify a two-term recurrence from a token's four early states and test finite-horizon closure."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def coordinates(first, second, target):
    """Minimum-norm fit for each token. The threshold applies to singular values."""
    basis = np.stack((first, second), axis=-1)
    gram = basis.swapaxes(1, 2) @ basis
    rhs = basis.swapaxes(1, 2) @ target[..., None]
    values, vectors = np.linalg.eigh(gram)
    keep = values > 1e-12 * values[:, -1:]
    inv = np.divide(1., values, out=np.zeros_like(values), where=keep)
    coefficients = vectors @ (inv[..., None] * (vectors.swapaxes(1, 2) @ rhs))
    return coefficients[..., 0], keep.sum(axis=1)


def weighted(first, second, coeff):
    return first * coeff[:, :1] + second * coeff[:, 1:]


def advance_four(coeff):
    # With columns (d3,d4), one application sends d3 to d4 and d4 to beta*d3+alpha*d4.
    companion = np.zeros((len(coeff), 2, 2), dtype=coeff.dtype)
    companion[:, 1, 0] = 1
    companion[:, :, 1] = coeff
    square = companion @ companion
    return ((np.eye(2) + square) @ (companion + square))[:, :, 1]


def check():
    rng = np.random.default_rng(12701)
    count, width = 101, 23
    first, second = rng.normal(size=(2, count, width))
    true = rng.uniform(-.8, .8, size=(count, 2))
    first[0] = second[0] = 0
    second[1] = 2 * first[1]
    third = weighted(first, second, true)
    fit, rank = coordinates(first, second, third)
    if rank.tolist() != [0, 1] + [2] * (count - 2):
        raise ValueError("incorrect rank for degenerate inputs")
    for i in range(count):
        ref = np.linalg.lstsq(np.stack((first[i], second[i]), axis=1), third[i], rcond=1e-6)[0]
        np.testing.assert_allclose(fit[i], ref, atol=1e-12)
    # For two degenerate cases use the identified recurrence. For full rank recover ground truth as well.
    left, right = second, third
    total = np.zeros_like(right)
    for _ in range(4):
        left, right = right, weighted(left, right, fit)
        total += right
    np.testing.assert_allclose(weighted(second, third, advance_four(fit)), total, atol=2e-12)
    np.testing.assert_allclose(fit[2:], true[2:], atol=2e-12)
    arbitrary = rng.normal(size=(count, width))
    c, _ = coordinates(first, second, arbitrary)
    residual = arbitrary - weighted(first, second, c)
    np.testing.assert_allclose((residual * first).sum(axis=-1), 0., atol=2e-12)
    np.testing.assert_allclose((residual * second).sum(axis=-1), 0., atol=2e-12)


def motions(states):
    h1, h2, h3, h4, h8 = states
    d2, d3, d4 = h2 - h1, h3 - h2, h4 - h3
    future = h8 - h4
    early, rank = coordinates(d2, d3, d4)
    roll = advance_four(early)
    optimal, _ = coordinates(d3, d4, future)
    projection = weighted(d3, d4, optimal)
    # The comparison borrows only the preceding token. No wrap-around at position zero.
    prior = [np.concatenate((np.zeros_like(a[:1]), a[:-1]), axis=0) for a in (d3, d4)]
    other, _ = coordinates(*prior, future)
    neighbor = weighted(*prior, other)
    predicted = weighted(d3, d4, roll)
    norm2 = lambda x: np.einsum("td,td->t", x, x).tolist()
    observed = dict(fitted=early.tolist(), fitted_rank=rank.tolist(), folded=roll.tolist(),
                    oracle=optimal.tolist(), energy=norm2(future), projected=norm2(projection),
                    neighbor_projected=norm2(neighbor), residual_energy=norm2(future - projection),
                    predicted_error=norm2(future - predicted), previous_energy=norm2(d4),
                    fit_residual=norm2(d4 - weighted(d2, d3, early)))
    edits = dict(recurrence=h4 + predicted, velocity=h4 + 4*d4, projection=h4 + projection,
                 complement=h8 - projection, neighbor=h4 + neighbor)
    return edits, observed


def run(args):
    import torch
    import transformers
    from candidate_margins import documents, fingerprint
    from causal_control import REV
    from huginn_runtime import initial, load_model, step, sync
    from return_head import coda

    start = perf_counter()
    check()
    torch.set_num_threads(6)
    rows = [json.loads(line) for line in args.reference.read_text().splitlines()]
    setup = rows[0]
    if (rows[-1]["kind"] != "complete" or setup["revision"] != REV
            or fingerprint(args.assets / "test.parquet") != setup["wiki_test_sha256"]
            or fingerprint(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("model or dataset identity differs")
    docs = {(r["corpus"], r["i"]): r for r in rows if r["kind"] == "document"}
    choices = {(r["corpus"], r["i"], r["arm"]): r["chosen"] for r in rows if r["kind"] == "arm"}
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    n = 0
    with torch.inference_mode(), args.output.open("x", buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r, allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"],
             wiki_test_sha256=setup["wiki_test_sha256"], pg19_panel_sha256=setup["pg19_panel_sha256"],
             reference_sha256=fingerprint(args.reference), torch=str(torch.__version__),
             transformers=transformers.__version__, numpy=np.__version__, relative_singular_cutoff=1e-6,
             device=torch.musa.get_device_name(), native_dtype="bfloat16", solve_dtype="float64")
        for corpus, i, meta, cpu in documents(args, tokenizer):
            doc = docs[corpus, i]
            labels = cpu[1:]
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if labels.tolist() != doc["labels"] or doc["meta"] != meta or token_hash != doc["token_sha256"]:
                raise ValueError("document identity differs")
            def event(**fields):
                emit(corpus=corpus, i=i, **fields)
            event(kind="document", token_sha256=doc["token_sha256"], seed=doc["seed"], labels=labels.tolist())
            pos = torch.arange(len(labels), device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            emb, _ = model.embed_inputs(cpu[None, :-1].to(args.device), position_ids=pos)
            h = initial(model, emb, doc["seed"])
            history, natives = {}, {}
            for depth in range(1, 9):
                h = step(model, h, emb, freq, depth)
                if depth in (1, 2, 3, 4, 8):
                    history[depth] = h[0].float().cpu().numpy().astype(np.float64)
                if depth in (4, 5, 6, 8):
                    scores = coda(model, h, freq)[0]
                    if scores.argmax(-1).tolist() != choices[corpus, i, f"bf{depth}"]:
                        raise ValueError(f"native choices differ at {corpus} {i} {depth}")
                    natives[f"native{depth}"] = scores.log_softmax(-1)
            teacher = natives["native8"]
            teacher_probability = teacher.exp()
            def evaluate(label, lp):
                kl = (teacher_probability * (teacher - lp)).sum(-1)
                event(kind="arm", arm=label, kl=kl.tolist(), chosen=lp.argmax(-1).tolist(),
                      nll=(-lp.gather(1, labels.to(args.device)[:, None])[:, 0]).tolist())
            for label, lp in natives.items():
                evaluate(label, lp)
            changed, geometry = motions([history[d] for d in (1, 2, 3, 4, 8)])
            event(kind="geometry", **geometry)
            for label, hidden in changed.items():
                approx = torch.from_numpy(hidden).float().to(device=args.device, dtype=h.dtype)
                evaluate(label, coda(model, approx[None], freq)[0].log_softmax(-1))
            n += len(labels)
        sync(args.device)
        if n != 3584 or out.tell() > 5 * 2**20:
            raise ValueError("panel length or evidence cap differs")
        emit(kind="complete", positions=n, documents=len(docs), seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    for name in ("assets", "books", "reference", "output"):
        p.add_argument(name, type=Path, nargs="?")
    p.add_argument("--device", default="musa")
    a = p.parse_args()
    if a.check:
        check()
        print("101 two-vector least-squares and four-step identities verified")
    else:
        if any(getattr(a, key) is None for key in ("assets", "books", "reference", "output")):
            p.error("assets, books, reference and output are required for capture")
        run(a)
