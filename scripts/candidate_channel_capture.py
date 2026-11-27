"""Measure paid shallow-vocabulary dot products by channel block for nine greedy actions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from logit_direction import digest, read
from terminal_direction_scaling import cpu_bf


GROUPS = 55
WIDTH = 96
COUNT = 9
DELTA = 1.7


def read_head(model):
    index = json.loads((model/"model.safetensors.index.json").read_text())
    part = index["weight_map"]["lm_head.weight"]
    with safe_open(model/part, framework="pt", device="cpu") as handle:
        weight = handle.get_tensor("lm_head.weight").bfloat16().contiguous()
    return weight


def ordered(scores):
    cutoff = scores.topk(COUNT, dim=1).values[:, -1:]
    greater, tied = scores > cutoff, scores == cutoff
    needed = COUNT - greater.sum(dim=1, keepdim=True)
    keep = greater | (tied & (tied.cumsum(dim=1, dtype=torch.int32) <= needed))
    ids = keep.nonzero(as_tuple=True)[1].reshape(len(scores), COUNT)
    order = scores.gather(1, ids).argsort(dim=1, descending=True, stable=True)
    return ids.gather(1, order)


def measure_chunk(weight, shallow, deep, label):
    scores, target_scores = (F.linear(h, weight).float() for h in (shallow, deep))
    ids = ordered(scores)
    chosen = scores.gather(1, ids)
    products = (weight[ids].float()*shallow.float()[:, None, :]).reshape(len(ids), COUNT, GROUPS, WIDTH)
    parts = products.sum(dim=-1)
    fp_sum = parts.sum(dim=-1)
    independent = (weight[ids[0]].double() @ shallow[0].double()).float()
    block_error = float((fp_sum[0]-independent).abs().max())
    rounded = fp_sum.bfloat16().float()
    rounded_error = float((rounded-chosen).abs().max())
    x = parts - parts.mean(dim=-1, keepdim=True)
    x -= x.mean(dim=1, keepdim=True)
    lp, lq = scores.log_softmax(dim=1), target_scores.log_softmax(dim=1)
    p, q = lp.exp(), lq.exp()
    def masses(prob):
        individual = prob.gather(1, ids[:, :-1])
        return torch.cat((individual, 1-individual.sum(dim=1, keepdim=True)), dim=1)
    rows = dict(ids=ids.int(), scores=chosen, blocks=x, teacher=target_scores.argmax(dim=1).int(),
        target=label.int(), base_kl=(q*(lq-lp)).sum(dim=1),
        base_nll=-lp.gather(1, label[:, None]).flatten(), p=masses(p), q=masses(q))
    return {k:v.numpy() for k,v in rows.items()}, block_error, rounded_error


@torch.inference_mode()
def capture_doc(weight, path):
    with np.load(path, allow_pickle=False) as raw:
        shallow, deep = (cpu_bf(raw[k]) for k in ("shallow", "teacher"))
        label = torch.from_numpy(raw["target"].astype(np.int64))
    chunks = []
    dot_error, rounded_error = 0., 0.
    for a, b, labels in zip(shallow.split(32), deep.split(32), label.split(32), strict=True):
        data, fp, bf = measure_chunk(weight, a, b, labels)
        chunks.append(data)
        dot_error, rounded_error = max(dot_error,fp), max(rounded_error,bf)
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}, dot_error, rounded_error


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    cap = read(args.capture)
    prev = json.loads(args.readout.read_text())
    if prev["hashes"][str(args.capture)] != digest(args.capture) or prev["hashes"][str(args.held)] != digest(args.held):
        raise ValueError("Huginn feature sources differ")
    held = np.load(args.held, allow_pickle=False)
    w = read_head(args.model)
    head_sha = sha256(memoryview(w.view(torch.int16).numpy())).hexdigest()
    old = json.loads(args.check.read_text())
    if head_sha != old["head_sha256"] or w.shape != (65536, GROUPS*WIDTH):
        raise ValueError("Wrong output head")
    rows = []
    checks = []
    for rec in cap[1:-1]:
        path = args.scratch / rec["file"]
        if digest(path) != rec["raw_sha256"]:
            raise ValueError("Changed source features")
        doc, error, rounding = capture_doc(w, path)
        n = len(doc["ids"])
        domain, i = rec["domain"], rec["i"]
        doc.update(domain=np.full(n, domain), document=np.full(n, i, dtype=np.int16),
                   position=np.arange(n, dtype=np.int16))
        check = dict(domain=domain, i=i, source_sha=rec["raw_sha256"], block_dot_error=error,
                     rounded_score_error=rounding)
        if domain in ("wiki_test", "pg19"):
            mask = (held["domain"] == domain) & (held["document"] == i)
            if not np.array_equal(doc["position"], held["position"][mask]) or not np.array_equal(doc["target"], held["target"][mask]):
                raise ValueError("Held labels or positions differ")
            check["baseline_top_diff"] = int(np.count_nonzero(doc["ids"][:, 0] != held["base__top"][mask]))
            check["teacher_top_diff"] = int(np.count_nonzero(doc["teacher"] != held["teacher_top"][mask]))
            check["mean_kl_abs_diff"] = float(np.abs(doc["base_kl"]-held["base__kl"][mask]).mean())
            doc["teacher"] = held["teacher_top"][mask].copy()
        if error > .00005 or rounding > .26 or check.get("mean_kl_abs_diff", 0.) > .0005:
            raise ValueError(f"Numerical replay failed: {check}")
        rows.append(doc)
        checks.append(check)
    combined = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if sum(c.get("baseline_top_diff", 0) for c in checks) > 4:
        raise ValueError("CPU replay differs on more than four held shallow choices")
    with args.rows.open("xb") as f:
        np.savez(f, **combined)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak > 4*2**30 or args.rows.stat().st_size > 48*2**20:
        raise MemoryError(f"Registered capture cap exceeded: RSS {peak}, file {args.rows.stat().st_size}")
    paths = (args.capture,args.held,args.readout,args.check,args.protocol,args.rows,Path(__file__))
    print(json.dumps(dict(revision=cap[0]["revision"],wiki_revision=cap[0]["wiki_revision"],
        train_hash=cap[0]["train_sha256"], books_hash=cap[0]["books_sha256"],
        head_sha=head_sha, checks=checks, seconds=perf_counter()-start, peak_bytes=peak,
        hashes={str(p):digest(p) for p in paths}), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","scratch","capture","held","readout","check","protocol","rows"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
