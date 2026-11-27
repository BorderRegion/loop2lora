"""Train equal-sized local and causal updates with immediate or subsequent true-loop losses."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from antithetic_loop_capture import head_input
from candidate_margins import FourBit
from causal_control import REV
from future_step_model import CoarseStep, OBJECTIVES, document, initialize_current
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read


INPUTS = ("e", "h3", "h4", "prob")


def stacked(root, records, fields, device):
    docs = [document(root, r, fields) for r in records]
    return {k: torch.stack([r[k] for r in docs]).to(device) for k in fields}


def applied(net, data, source):
    return net(*(data[k] for k in INPUTS), source)


def future(model, h, e, freq, j):
    for t in range(7, 7+j):
        h = step(model, h, e, freq, t)
    return h


def token_kl(teacher, student):
    return (teacher.exp() * (teacher-student)).sum(-1)


@torch.no_grad()
def validate(model, net, data, source):
    totals = np.zeros(3)
    count = 0
    freq = model.freqs_cis[:, :data["e"].shape[1]]
    for i in range(len(data["e"])):
        d = {k: v[i:i+1] for k, v in data.items()}
        h = applied(net, d, source)
        predicted = model.lm_head(head_input(model, h, freq)).float().log_softmax(-1)
        original, target = [model.lm_head(d[k]).float().log_softmax(-1) for k in ("bf8", "y6")]
        totals += [float(token_kl(original, predicted).sum()), float(token_kl(target, predicted).sum()),
                   int((original.argmax(-1) == predicted.argmax(-1)).sum())]
        count += h.shape[1]
    return dict(original_kl=totals[0]/count, two_step_kl=totals[1]/count, matches=int(totals[2]))


def fit_epoch(model, net, optimizer, data, arm, epoch):
    source, objective = arm.split("_")
    order = np.random.default_rng(196100+epoch).permutation(len(data["e"]))
    n = data["e"].shape[1]
    freq = model.freqs_cis[:, :n]
    losses = [[] for _ in range(3)]
    for batch, offset in enumerate(range(0, len(order), 4)):
        indexes = torch.tensor(order[offset:offset+4], device="musa")
        d = {k: data[k].index_select(0, indexes) for k in INPUTS}
        j = (epoch+batch) % 3 if objective == "future" else 0
        subset = torch.arange(0, n, 4, device="musa")[None, :] + ((indexes + epoch) % 4)[:, None]
        lanes = torch.arange(len(indexes), device="musa")[:, None]
        with torch.no_grad():
            wanted = data[f"y{6+j}"][indexes[:, None], subset]
            reference = model.lm_head(wanted).float().log_softmax(-1)
        candidate = future(model, applied(net, d, source), d["e"], freq, j)
        selected = head_input(model, candidate, freq)[lanes, subset]
        lp = model.lm_head(selected).float().log_softmax(-1)
        loss = token_kl(reference, lp).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if not torch.isfinite(norm) or not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite coarse-step training at {arm}, {epoch}, {batch}")
        optimizer.step()
        losses[j].append(float(loss.detach()))
    return {str(j): dict(updates=len(v), kl=float(np.mean(v))) for j, v in enumerate(losses) if v}


def save_weights(path, state):
    with path.open("xb") as f:
        torch.save(state, f)
    return digest(path)


def main(args):
    start = perf_counter()
    cap = read(args.capture)
    if (cap[0]["revision"] != REV or cap[-1]["positions"] != 12032
            or cap[0]["hashes"][str(args.protocol)] != digest(args.protocol)):
        raise ValueError("Incorrect training capture")
    model, _ = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    stock = FourBit(model)
    fit = [d for d in cap[1:-1] if d["domain"] == "fit"]
    valid = [d for d in cap[1:-1] if d["domain"] == "validation"]
    if len(fit) != 96 or len(valid) != 12 or {d["meta"]["article"] for d in fit} & {d["meta"]["article"] for d in valid}:
        raise ValueError("Training and validation document split failed")
    train = stacked(args.scratch, fit, INPUTS+("h6", "y6", "y7", "y8"), "musa")
    validation = stacked(args.scratch, valid, INPUTS+("bf8", "y6"), "musa")
    torch.manual_seed(196301)
    net = CoarseStep().to("musa")
    args.weights.mkdir(parents=True, exist_ok=True)
    with (args.out/"fit.jsonl").open("x", buffering=1) as log, stock.apply():
        def emit(**r):
            log.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        warm = initialize_current(net, train)
        del train["h6"]
        start_weights = net.packed_state()
        price = sum(v.numel()*v.element_size() for v in start_weights.values())
        if price > 40_000_000:
            raise ValueError("Registered parameter size exceeded")
        base_sha = save_weights(args.weights/"ridge.pt", start_weights)
        net.load_state_dict(start_weights)
        base = validate(model, net, validation, "past")
        if base != validate(model, net, validation, "self"):
            raise ValueError("Initial local and causal controls differ")
        emit(kind="setup", revision=REV, wiki_revision=cap[0]["wiki_revision"], train_positions=7680,
             validation_positions=768, epochs=4, batch=4, positions_per_document_per_update=20,
             cost_bytes=price, init=warm, ridge_sha=base_sha, initial_validation=base,
             hashes={str(p): digest(p) for p in (args.capture, args.protocol, Path(__file__), Path(__file__).with_name("future_step_model.py"))})
        for arm in OBJECTIVES:
            net.load_state_dict(start_weights)
            slow = [net.current, net.bias]
            other = [p for p in net.parameters() if all(p is not s for s in slow)]
            opt = torch.optim.AdamW([dict(params=slow, lr=.00015), dict(params=other, lr=.00045)],
                                    weight_decay=.01, foreach=False)
            best_score, best_epoch, best = base["original_kl"], 0, start_weights
            for epoch in range(4):
                losses = fit_epoch(model, net, opt, train, arm, epoch)
                score = validate(model, net, validation, arm.split("_")[0])
                if score["original_kl"] < best_score:
                    best_score, best_epoch, best = score["original_kl"], epoch+1, net.packed_state()
                peak = torch.musa.max_memory_allocated()
                if peak > 28*2**30:
                    raise MemoryError("Registered training memory exceeded")
                emit(kind="epoch", arm=arm, epoch=epoch+1, train_by_future=losses, validation=score,
                     peak=peak, elapsed=perf_counter()-start)
            net.load_state_dict(best)
            reproduced = validate(model, net, validation, arm.split("_")[0])
            if abs(reproduced["original_kl"]-best_score) > 1e-6:
                raise ValueError("The BF16 checkpoint changes validation quality")
            name = arm + ".pt"
            checksum = save_weights(args.weights/name, best)
            emit(kind="selected", arm=arm, epoch=best_epoch, validation=reproduced, file=name, sha=checksum)
            del opt
        sync("musa")
        size = sum(p.stat().st_size for p in args.weights.glob("*.pt"))
        if size > 220*2**20:
            raise ValueError("Checkpoint allocation exceeded")
        emit(kind="complete", seconds=perf_counter()-start, peak_bytes=torch.musa.max_memory_allocated(), bytes=size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "capture", "protocol", "scratch", "weights", "out"):
        p.add_argument(key, type=Path)
    main(p.parse_args())
