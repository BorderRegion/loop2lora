"""Test an in-sweep correction and separate its effect on current queries and downstream history."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from candidate_margins import documents
from causal_control import REV
from delayed_secants import attention_history
from distributed_refresh import arm_result, verify_arm
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from midpoint_response import half, measure, native_states, token_digest
from midpoint_response_fit import ARMS
from return_head import coda


def estimate(name, data, weights, target):
    destination = "end" if name == "late" else "mid"
    basis = weights[destination+"_basis"]
    local = weights[name+"_bias"]
    coords = 0.
    for i, key in enumerate(ARMS[name]):
        v = (data[key] - weights[name+"_mean"][i]) / weights[name+"_scale"][i]
        local = local + v * weights[name+"_gain"][i]
        coords = coords + v @ weights[name+"_weights"][i]
    delta = local + coords @ basis.T
    privileged = local + ((target-local) @ basis) @ basis.T
    energy = float(target.square().sum())
    def relative(x):
        return float((target-x).square().sum())/max(energy, 1e-15)
    return delta, privileged, dict(learned=relative(delta), projected=relative(privileged),
                                    diagonal=relative(local), target_energy=energy)


def finish(model, midpoint, e, freq, history=None, audits=None):
    with attention_history(history, audits) as kv:
        endpoint = half(model, midpoint.to(e.dtype), freq, 2, 4, 6)
        state = step(model, endpoint, e, freq, 7)
        logits = coda(model, state, freq)[0]
    if len(kv) != 2+4+2:
        raise ValueError("wrong count of consuming attention layers")
    return logits, kv


@torch.inference_mode()
def run(args):
    started = perf_counter()
    ref = read(args.reference)
    cal, fit = (json.loads(p.read_text()) for p in (args.calibration, args.fit))
    if (not all(r["revision"] == REV for r in (ref[0], cal, fit))
            or cal["protocol_sha256"] != digest(args.protocol) or cal["reference_sha256"] != digest(args.reference)
            or fit["weights_sha256"] != digest(args.weights) or fit["calibration_sha256"] != digest(args.calibration)
            or ref[0]["wiki_test_sha256"] != digest(args.assets/"test.parquet")
            or ref[0]["pg19_panel_sha256"] != digest(args.books)):
        raise ValueError("model, data, fit or protocol mismatch")
    with np.load(args.weights, allow_pickle=False) as pack:
        weights = {k:torch.from_numpy(pack[k]).to(args.device) for k in pack.files}
    known = {(r["corpus"],r["i"],r["arm"]):r for r in ref if r["kind"]=="arm" and r["arm"].startswith("native")}
    docs = {(r["corpus"],r["i"]):r for r in ref if r["kind"]=="document"}
    train_titles = {d["article"] for d in cal["documents"]}
    model, tok = load_model(args.assets/"huginn", args.device)
    if model.config.test_time_noise or len(model.transformer.core_block) != 4:
        raise ValueError("model no longer has the measured four-block recurrence")
    count = 0
    with args.output.open("x", buffering=1) as out:
        def emit(**fields):
            out.write(json.dumps(fields, separators=(",",":"), allow_nan=False)+"\n")
        emit(kind="setup", revision=REV, wiki_revision=ref[0]["wiki_revision"],
             wiki_test_sha256=ref[0]["wiki_test_sha256"], pg19_panel_sha256=ref[0]["pg19_panel_sha256"],
             reference_sha256=digest(args.reference), calibration_sha256=digest(args.calibration),
             fit_sha256=digest(args.fit), protocol_sha256=digest(args.protocol),
             weights_sha256=fit["weights_sha256"], torch=str(torch.__version__), transformers=transformers.__version__,
             device=torch.musa.get_device_name())
        for corpus, i, meta, cpu in documents(args, tok):
            doc = docs[corpus, i]
            if (token_digest(cpu) != doc["token_sha256"] or cpu[1:].tolist() != doc["labels"]
                    or meta.get("article") in train_titles):
                raise ValueError("sequence identity or split mismatch")
            labels = cpu[1:].to(args.device)
            e, freq, ends, mids = native_states(model, cpu, doc["seed"], args.device, 8)
            scores = {t:coda(model, ends[t], freq)[0] for t in (4,5,6,7,8)}
            teacher = scores[8].log_softmax(-1)
            p = teacher.exp()
            pair = torch.tensor(doc["pair"], device=args.device)
            def record(name, logits):
                values = arm_result(logits, teacher, p, pair, labels)
                key = corpus,i,name
                if key in known:
                    verify_arm(values, known[key], key)
                emit(kind="arm", corpus=corpus, i=i, arm=name, **values)
            for depth, logits in scores.items():
                record(f"native{depth}", logits)
            obs, err = measure(model, e, freq, ends, mids)
            center = obs["now"]
            base, base_kv = finish(model, mids[4], e, freq)
            exact, exact_kv = finish(model, mids[6], e, freq)
            if not torch.equal(base, scores[5]) or not torch.equal(exact, scores[7]):
                raise ValueError("split at the midpoint did not reproduce native scores")
            packed_center, _ = finish(model, center, e, freq)
            record("packed_center", packed_center)
            mse, primary = {}, None
            for arm in ARMS:
                target = ends[6].float()-ends[4].float() if arm=="late" else mids[6].float()-center
                delta, privileged, mse[arm] = estimate(arm, obs, weights, target)
                if arm=="late":
                    endpoint = (ends[4].float()+delta).to(e.dtype)
                    logits = coda(model, step(model, endpoint, e, freq, 7), freq)[0]
                else:
                    corrected = (center+delta).to(e.dtype)
                    logits, path_kv = finish(model, corrected, e, freq)
                    if arm=="motion":
                        primary = corrected, path_kv, logits
                        projected, _ = finish(model, center+privileged, e, freq)
                        record("projected_mid", projected)
                record(arm, logits)
            audits = [] if i==0 else None
            first_error = 0.
            for name, point, history, joint in (("motion", *primary), ("ideal", mids[6], exact_kv, exact)):
                current, _ = finish(model, point, e, freq, base_kv, audits)
                past, _ = finish(model, mids[4], e, freq, history)
                record(name+"_current", current)
                record(name+"_past", past)
                first_error = max(first_error, float((current[0]-joint[0]).abs().max()),
                                  float((past[0]-base[0]).abs().max()))
                if i==0:
                    restored, _ = finish(model, point, e, freq, history)
                    if not torch.equal(restored, joint):
                        raise ValueError("own-history current-row substitution changed logits")
            if first_error > .13:
                raise ValueError(f"first token unexpectedly depends on past: {first_error}")
            emit(kind="document", corpus=corpus, i=i, meta=meta, token_sha256=doc["token_sha256"],
                 seed=doc["seed"], labels=doc["labels"], pair=doc["pair"], relative_midpoint=err,
                 first_max_logit=first_error, attention_audits=audits or [], reconstruction=mse)
            count += len(labels)
        if count!=3584 or out.tell()>8*2**20:
            raise ValueError("panel or evidence size differs")
        sync(args.device)
        emit(kind="complete", positions=count, seconds=perf_counter()-started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","reference","protocol","calibration","fit","weights","output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="musa")
    run(parser.parse_args())
