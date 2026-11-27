"""Calibrate the timing of four causal reinjections into a frozen recurrent core."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from candidate_margins import documents
from causal_control import REV, TRAIN_HASH
from huginn_runtime import article_panel, initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights, WEIGHTS
from midpoint_response import token_digest
from return_head import coda


DEPTHS = (4, 5, 6, 8)
BASES = ("stock", "merged")
DESIGN = {
    "constant": np.ones((4, 1)),
    "trend": np.column_stack((np.ones(4), np.linspace(-1, 1, 4))),
    "phase": np.eye(4),
}
UNIT = (1., 1., 1., 1.)


@dataclass
class Example:
    embedding: torch.Tensor
    start: torch.Tensor
    freq: torch.Tensor
    labels: torch.Tensor
    teacher: torch.Tensor


def prepare(model, cpu_ids, seed, depths):
    ids = cpu_ids.to("musa")
    pos = torch.arange(len(ids)-1, device=ids.device)
    freq = model.freqs_cis.index_select(1, pos)
    embedding, _ = model.embed_inputs(ids[None, :-1], position_ids=pos)
    h0 = initial(model, embedding, seed)
    h = h0
    native = {}
    for t in range(1, 9):
        h = step(model, h, embedding, freq, t)
        if t in depths:
            native[t] = coda(model, h, freq)[0].log_softmax(-1)
    return Example(embedding, h0, freq, ids[1:], native[8]), native


def four_logits(model, ex, gains):
    h = ex.start
    for t, gain in enumerate(gains, 1):
        e = ex.embedding if gain == 1. else ex.embedding * float(gain)
        h = step(model, h, e, ex.freq, t)
    return coda(model, h, ex.freq)[0]


def kl(q, teacher):
    return (teacher.exp() * (teacher-q)).sum(-1)


def check_memory():
    if torch.musa.max_memory_allocated() > 24*2**30:
        raise MemoryError("registered allocation cap exceeded")


def estimate_fisher(model, examples):
    loss, count = 0., 0
    grad = np.zeros(4)
    fisher = np.zeros((4,4))
    difference = .125
    offsets = difference*np.eye(4)
    for ex in examples:
        base = four_logits(model, ex, UNIT).log_softmax(-1)
        prob = base.exp()
        loss += float(kl(base, ex.teacher).sum())
        derivatives = []
        for direction in offsets:
            plus = four_logits(model, ex, np.exp(direction))
            minus = four_logits(model, ex, np.exp(-direction))
            derivatives.append((plus-minus) / (2*difference))
        j = torch.stack(derivatives, -1)
        # Subtract one expectation per token to remove changes shared by all logits.
        j -= (j*prob[:,:,None]).sum(1,keepdim=True)
        matrix = j.reshape(-1,4)
        grad += (matrix.T @ (prob-ex.teacher.exp()).reshape(-1)).cpu().double().numpy()
        fisher += (matrix.T @ (matrix*prob.reshape(-1,1))).cpu().double().numpy()
        count += len(ex.labels)
        check_memory()
    return loss/count, grad/count, (fisher+fisher.T)/(2*count)


def validation(model, examples, policies):
    losses = {}
    for gain in dict.fromkeys(policies):
        per_document = []
        for ex in examples:
            q = four_logits(model, ex, gain).log_softmax(-1)
            per_document.append(float(kl(q, ex.teacher).mean()))
        losses[gain] = per_document
    return losses


def fit(model, train, valid):
    loss, gradient, fisher = estimate_fisher(model, train)
    trials = {}
    for name, X in DESIGN.items():
        curvature = X.T @ (fisher + .01*np.eye(4)) @ X
        update = -X @ np.linalg.solve(curvature, X.T @ gradient)
        update /= max(1., np.abs(update).max()/.5)
        trials[name] = [tuple(np.exp(s*update)) for s in (0., .5, 1.)]
    scores = validation(model, valid, [g for menu in trials.values() for g in menu])
    chosen, trace = {}, {}
    for name, options in trials.items():
        means = [float(np.mean(scores[g])) for g in options]
        chosen[name] = options[int(np.argmin(means))]
        trace[name] = []
        for g, observed in zip(options, means):
            theta = np.log(g)
            predicted = gradient@theta + .5*theta@fisher@theta
            trace[name].append(dict(gains=g, predicted_train_kl_change=float(predicted),
                                    valid_mean=observed, valid_documents=scores[g]))
    chosen["reverse"] = tuple(reversed(chosen["phase"]))
    record = dict(training_native_kl=loss, gradient=gradient.tolist(), fisher=fisher.tolist(),
                  eigenvalues=np.linalg.eigvalsh(fisher).tolist(), validation=trace, gains=chosen)
    return chosen, record


def per_token(q, ex):
    return dict(kl=kl(q, ex.teacher).cpu().numpy(),
                nll=(-q.gather(1, ex.labels[:,None])[:,0]).cpu().numpy(),
                top=q.argmax(-1).cpu().numpy().astype(np.int32))


@torch.inference_mode()
def main(args):
    started = perf_counter()
    torch.set_num_threads(4)
    panel = read(args.panel)
    previous = read(args.baseline)
    setup = panel[0]
    if (panel[-1]["kind"] != "complete" or previous[-1]["kind"] != "complete"
            or setup["revision"] != REV or digest(args.train) != TRAIN_HASH
            or digest(args.assets/"test.parquet") != setup["wiki_test_sha256"]
            or digest(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("revision, reference or data changed")
    documents_by_id = {(r["corpus"],r["i"]): r for r in panel if r["kind"] == "document"}
    old_scores = {(r["corpus"],r["i"],r["arm"]): r for r in previous if r["kind"] == "article"}
    model, tok = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    merged = MergedWeights(model, args.checkpoint)
    train = article_panel(args.train, tok, 32, 12, 180001)
    valid = article_panel(args.train, tok, 32, 8, 180002, exclude_titles=[m["article"] for m,_ in train])
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"run.jsonl").open("x",buffering=1) as log:
        def emit(**fields):
            log.write(json.dumps(fields,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup", model_revision=REV, wiki_revision=setup["wiki_revision"],
             train_sha256=TRAIN_HASH, wiki_sha256=setup["wiki_test_sha256"], pg19_sha256=setup["pg19_panel_sha256"],
             references={str(p):digest(p) for p in (args.panel,args.baseline,args.protocol,Path(__file__))},
             merged_sha256=WEIGHTS, torch=str(torch.__version__),transformers=transformers.__version__,
             card=torch.musa.get_device_name(),width=model.lm_head.in_features)
        calibration = {}
        for role, docs, start_seed in (("fit",train,180100),("validation",valid,180200)):
            calibration[role] = []
            for i,(meta,cpu) in enumerate(docs):
                ex,_ = prepare(model,cpu,start_seed+i,(8,))
                calibration[role].append(ex)
                emit(kind="calibration_document",role=role,i=i,meta=meta,seed=start_seed+i,
                     token_sha256=token_digest(cpu),positions=len(cpu)-1)
        schedules = {}
        for base in BASES:
            with merged.apply() if base=="merged" else nullcontext():
                schedules[base], trace = fit(model, calibration["fit"], calibration["validation"])
            emit(kind="fit",base=base,**trace)
        del calibration
        all_rows = []
        for domain,i,meta,cpu in documents(args,tok):
            previous_doc = documents_by_id[domain,i]
            if previous_doc["token_sha256"]!=token_digest(cpu) or previous_doc["meta"]!=meta:
                raise ValueError("held-out identity changed")
            seed = previous_doc["seed"]
            ex,native = prepare(model,cpu,seed,DEPTHS)
            rows = {f"native{d}":per_token(z,ex) for d,z in native.items()}
            for base in BASES:
                with merged.apply() if base=="merged" else nullcontext():
                    by_gain = {UNIT:rows["native4"]} if base=="stock" else {}
                    for name,gain in {"unit":UNIT,**schedules[base]}.items():
                        if gain not in by_gain:
                            by_gain[gain] = per_token(four_logits(model,ex,gain).log_softmax(-1),ex)
                        rows[f"{base}_{name}"] = by_gain[gain]
            reference_errors = []
            for old_name,new_name in [(f"native{d}",f"native{d}") for d in DEPTHS]+[("merged4","merged_unit")]:
                old = old_scores[domain,i,old_name]
                actual = rows[new_name]
                refmetrics = dict(kl=np.mean(actual["kl"]), nll=np.mean(actual["nll"]),
                                  top1=np.mean(actual["top"]==rows["native8"]["top"]))
                reference_errors.extend(abs(float(v)-old[k]) for k,v in refmetrics.items())
            if max(reference_errors)>.00002:
                raise ValueError(f"E025 baseline changed on {domain}-{i}: {max(reference_errors)}")
            arrays = {f"{arm}__{key}":v for arm,values in rows.items() for key,v in values.items()}
            arrays.update(domain=np.full(len(ex.labels),domain),document=np.full(len(ex.labels),i),
                          position=np.arange(len(ex.labels)),target=ex.labels.cpu().numpy().astype(np.int32))
            all_rows.append(arrays)
            emit(kind="test_document",domain=domain,i=i,meta=meta,seed=seed,token_sha256=token_digest(cpu),
                 positions=len(ex.labels),max_reference_error=max(reference_errors),
                 mean_kl={k:float(v["kl"].mean()) for k,v in rows.items()})
            check_memory()
        with (args.output/"positions.npz").open("xb") as handle:
            np.savez_compressed(handle,**{k:np.concatenate([r[k] for r in all_rows]) for k in all_rows[0]})
        sync("musa")
        emit(kind="complete",seconds=perf_counter()-started,peak_bytes=torch.musa.max_memory_allocated(),
             positions_sha256=digest(args.output/"positions.npz"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","books","panel","baseline","checkpoint","protocol","output"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
