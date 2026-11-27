"""Collect frozen Coda sublayer readouts on a fixed four-sweep candidate set."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from causal_control import REV, TRAIN_HASH
from delayed_secants import attention_history
from depth_bank_readouts import scores
from huginn_runtime import article_panel, load_model, step, sync
from logit_direction import digest
from middle_entry import expand, initialize, predict
from midpoint_response import token_digest
from return_head import coda
from shortlist_tail_ceiling import top_ids


def readout(model, latent, freq):
    stages = []
    blocks = model.transformer.coda
    with ExitStack() as hooks:
        hooks.enter_context(blocks[0].register_forward_pre_hook(lambda mod, args: stages.append(args[0])))
        for block in blocks:
            for module in (block.norm_2, block.norm_4):
                hooks.enter_context(module.register_forward_hook(lambda mod, args, out: stages.append(out)))
        logits = coda(model, latent, freq)
    if len(stages) != 5:
        raise ValueError("wrong number of Coda sublayers")
    return logits, [model.transformer.ln_f(h) for h in stages]


def menu_observations(model, budget, teacher, labels, audit):
    base = budget[0][0]
    order = np.stack([top_ids(row, 33) for row in base.cpu().numpy()])
    ids = torch.as_tensor(order[:, :32].copy(), device=base.device)
    outside = torch.as_tensor(order[:, 32:].copy(), device=base.device)
    words = model.lm_head.weight[ids].float()
    eta, components = [], []
    checks = []
    for logits, stages in budget:
        selected = logits.gather(1, ids)
        tail = logits.scatter(1, ids, -torch.inf).logsumexp(1, keepdim=True)
        odds = selected - tail
        state = torch.stack(stages, dim=-1).float()
        projected = torch.bmm(words, state)
        diff = projected[:, :, 1:] - projected[:, :, :-1]
        diff = diff - diff.mean(1, keepdim=True)
        if audit:
            exact = words[11].cpu().double().numpy() @ state[11].cpu().double().numpy()
            error = float(np.abs(exact - projected[11].cpu().numpy()).max())
            rounding = float(torch.max((projected[:, :, -1] - selected).abs() / (1 + selected.abs())))
            if error > .001 or rounding > .012:
                raise ValueError(f"candidate dots disagree with FP64 or native head {error} {rounding}")
            checks.append([error, rounding])
        eta.append(odds.cpu().numpy())
        components.append(diff.half().cpu().numpy())
    base_tail = base.scatter(1, ids, -torch.inf).logsumexp(1)
    teacher_tail = teacher.scatter(1, ids, -torch.inf).logsumexp(1)
    base_lp = base.log_softmax(1)
    teacher_lp = teacher.log_softmax(1)
    kl = (teacher_lp.exp() * (teacher_lp - base_lp)).sum(1)
    out = dict(ids=ids.cpu().numpy().astype(np.uint16),
               outside=outside[:, 0].cpu().numpy().astype(np.uint16),
               eta=np.stack(eta), components=np.stack(components),
               teacher_mass=teacher_lp.gather(1, ids).exp().cpu().numpy(),
               teacher_out_mass=(teacher_tail - teacher.logsumexp(1)).exp().cpu().numpy(),
               outside_max_logcond=(base.gather(1, outside)[:, 0] - base_tail).cpu().numpy(),
               gold_logcond=(base.gather(1, labels[:, None])[:, 0] - base_tail).cpu().numpy(),
               base_kl=kl.cpu().numpy())
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("nonfinite compact observables")
    return out, checks


def one(model, cpu, seed, weights, audit):
    device = model.lm_head.weight.device
    e, origin, freq = initialize(model, cpu, seed, device)
    states, banks = {0: origin}, {}
    for d in range(1, 9):
        with attention_history() as past:
            states[d] = step(model, states[d - 1], e, freq, d)
        banks[d] = past
    native = {}
    for d in range(4, 9):
        with attention_history() as past:
            logits, stages = readout(model, states[d], freq)
        native[d] = (logits[0], [x[0] for x in stages])
    final_bank = past
    teacher = native[8][0]
    # Each lane observes the canonical step-indexed past. Only its present key/value is private.
    start_at = (5, 4, 3, 2, 4, 1)
    names = ("late4", "late5", "late6", "late7", "cal5", "late8")
    _, calibrated = predict(weights, "plain", origin, e)
    h = torch.cat([calibrated if n == "cal5" else origin for n in names])
    embed = e.expand_as(h).contiguous()
    audited = [] if audit else None
    for depth in range(1, 9):
        with attention_history(expand(banks[depth], len(names)), audited if depth == 5 else None):
            new = step(model, h, embed, freq, depth)
        h = torch.stack([new[i] if depth >= first else h[i] for i, first in enumerate(start_at)])
    with attention_history(expand(final_bank, len(names)), audited):
        late_logits, late_stages = readout(model, h, freq)
    if not torch.equal(late_logits[-1], teacher):
        raise ValueError("eight-sweep lane with private present does not restore native full logits")
    late = {name: (late_logits[i], [x[i] for x in late_stages]) for i, name in enumerate(names)}
    actual = {f"native{d}": a[0] for d, a in native.items()}
    actual.update({name: a[0] for name, a in late.items()})
    labels = cpu[1:].to(device)
    quality = {k: scores(v, teacher.log_softmax(1), labels) for k, v in actual.items()}
    arrays, checks = {}, {}
    for anchor, path in (("native", [native[d] for d in range(4, 9)]),
                         ("late", [late[f"late{d}"] for d in range(4, 9)])):
        data, check = menu_observations(model, path, teacher, labels, audit)
        arrays.update({anchor + "_" + k: a for k, a in data.items()})
        checks[anchor] = check
    return arrays, quality, dict(history=audited or [], projections=checks)


@torch.inference_mode()
def run(args):
    begin = perf_counter()
    earlier = json.loads(args.manifest.read_text())
    ceiling = json.loads(args.ceiling.read_text())
    old = json.loads(args.costs.read_text())
    if (earlier["revision"] != REV or digest(args.train) != TRAIN_HASH
            or earlier["test_sha256"] != digest(args.assets / "test.parquet")
            or earlier["pg19_sha256"] != digest(args.books)
            or ceiling["input_hashes"]["protocol"] != digest(args.protocol)
            or min(c["32"]["max_equal_kl_ratio"] for c in ceiling["domains"].values()) < 1.15
            or old["inputs_sha256"]["weights.npz"] != digest(args.weights)):
        raise ValueError("prerequisite, model, corpus, or economic gate differs")
    model, tok = load_model(args.assets / "huginn", "musa")
    with np.load(args.weights, allow_pickle=False) as stored:
        weights = {k: torch.from_numpy(stored[k]).float().to("musa") for k in stored.files if k.startswith("plain_")}
    train = article_panel(args.train, tok, 64, 16, 163100)
    used = {x["meta"]["article"] for x in earlier["documents"] if x["corpus"] in ("wiki_test", "train")}
    used.update(m["article"] for m, _ in train)
    test = article_panel(args.assets / "test.parquet", tok, 64, 8, 163200, exclude_titles=used)
    docs = [(domain, i, m, ids) for domain, collection in (("train", train), ("wiki_test", test))
            for i, (m, ids) in enumerate(collection)]
    for i, elem in enumerate(json.loads(args.books.read_text())["records"]):
        docs.append(("pg19", i, {k: v for k, v in elem.items() if k != "tokens"} | {"panel_offset": 960},
                     torch.tensor(elem["tokens"][960:1025])))
    if len(docs) != 32 or any(len(ids) != 65 for _, _, _, ids in docs):
        raise ValueError("unexpected panel size")
    arrays = {}
    with args.output.open("x", buffering=1) as file:
        def emit(**data):
            file.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=earlier["wiki_revision"], test_sha256=earlier["test_sha256"],
             train_sha256=TRAIN_HASH, pg19_sha256=earlier["pg19_sha256"], reference_sha256=digest(args.manifest),
             protocol_sha256=digest(args.protocol), ceiling_sha256=digest(args.ceiling), weights_sha256=digest(args.weights),
             torch=str(torch.__version__), transformers=transformers.__version__, device=torch.musa.get_device_name())
        for index, (domain, i, meta, cpu) in enumerate(docs):
            seed = 163300 + index
            packed, metrics, checks = one(model, cpu, seed, weights, i == 0)
            for key, value in packed.items():
                arrays.setdefault(key, []).append(value)
            emit(kind="document", index=index, corpus=domain, i=i, meta=meta, tokens=cpu.tolist(), seed=seed,
                 token_sha256=token_digest(cpu), native=metrics, checks=checks)
        with args.observations.open("xb") as out:
            np.savez_compressed(out, **{k: np.stack(v) for k, v in arrays.items()})
        sync("musa")
        if args.observations.stat().st_size + file.tell() > 12 * 2**20:
            raise ValueError("capture exceeds archive limit")
        emit(kind="complete", documents=len(docs), positions=len(docs) * 64,
             observations_sha256=digest(args.observations), seconds=perf_counter() - begin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "train", "books", "manifest", "ceiling", "costs", "weights", "protocol", "observations", "output"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
