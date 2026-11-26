"""Collect current half-Core responses and future teaching targets on disjoint articles."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from causal_control import REV, TRAIN_HASH
from huginn_runtime import article_panel, initial, load_model, step, sync
from logit_direction import digest, read


TRAIN_DOCS = 48
SIGN_SEED = 151039


def token_digest(cpu):
    return hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()


def native_states(model, cpu, seed, device, last):
    pos = torch.arange(len(cpu) - 1, device=device)
    freq = model.freqs_cis.index_select(1, pos)
    e, _ = model.embed_inputs(cpu[None, :-1].to(device), position_ids=pos)
    h = initial(model, e, seed)
    ends, mids = {}, {}
    for depth in range(1, last + 1):
        with model.transformer.core_block[1].register_forward_hook(
                lambda m, a, out: mids.update({depth: out})):
            h = step(model, h, e, freq, depth)
        ends[depth] = h
    return e, freq, ends, mids


def half(model, state, freq, first, last, depth):
    start = len(model.transformer.prelude) + (depth-1) * len(model.transformer.core_block)
    for i in range(first, last):
        state = model.transformer.core_block[i](state, freq, torch.tensor(start+i), None, None)
    return state


def measure(model, e, freq, ends, mids):
    h3 = ends[3]
    delta = .5 * (h3.float() - ends[2].float())
    rng = torch.Generator(device="cpu").manual_seed(SIGN_SEED)
    signs = (2 * torch.randint(2, (h3.shape[-1],), generator=rng) - 1).to(h3.device)
    features = {}
    for prefix, shift in (("physical", delta), ("signed", delta * signs)):
        states = torch.cat((h3, (h3.float()+shift).to(h3.dtype), (h3.float()-shift).to(h3.dtype)))
        lifted = model.transformer.adapter(torch.cat((states, e.expand_as(states)), dim=-1))
        zero, plus, minus = half(model, lifted, freq, 0, 2, 4).float().split(1, dim=0)
        if prefix == "physical":
            center = zero
        elif not torch.equal(center, zero):
            raise ValueError("the equal-shape unperturbed probes disagree")
        features[prefix+"_odd"] = .5 * (plus-minus)
        features[prefix+"_even"] = .5 * (plus+minus) - zero
    features.update(now=center, old=mids[3].float()-mids[2].float(), fresh=center-mids[3].float())
    relative = float((center - mids[4].float()).norm() / mids[4].float().norm())
    if relative > .01:
        raise ValueError(f"batched center changed by {relative:g}")
    return features, relative


@torch.inference_mode()
def collect(args):
    started = perf_counter()
    ref = read(args.reference)
    if (ref[0]["revision"] != REV or digest(args.train) != TRAIN_HASH
            or ref[-1].get("kind") != "complete"):
        raise ValueError("calibration or model identity mismatch")
    model, tok = load_model(args.assets/"huginn", args.device)
    if model.config.test_time_noise or len(model.transformer.core_block) != 4:
        raise ValueError("requires the deterministic four-block Core")
    docs = article_panel(args.train, tok, 96, TRAIN_DOCS, 62020)
    manifest = [meta for meta, _ in docs]
    old_manifest = json.loads(args.manifest.read_text())
    if manifest != old_manifest[:TRAIN_DOCS]:
        raise ValueError("calibration article identities differ")
    heldout = {r["token_sha256"] for r in ref if r["kind"] == "document"}
    if heldout.intersection(m["sha256"] for m in manifest) or len({m["sha256"] for m in manifest}) != TRAIN_DOCS:
        raise ValueError("overlap or duplicate in calibration")
    args.scratch.mkdir(parents=True, exist_ok=False)
    arrays, center_errors = {}, []
    for i, (_, cpu) in enumerate(docs):
        e, freq, ends, mids = native_states(model, cpu, 206200+i, args.device, 6)
        obs, err = measure(model, e, freq, ends, mids)
        center_errors.append(err)
        obs["target_mid"] = mids[6].float() - obs["now"]
        obs["target_end"] = ends[6].float() - ends[4].float()
        for key, value in obs.items():
            if i == 0:
                arrays[key] = np.lib.format.open_memmap(args.scratch/f"{key}.npy", mode="w+", dtype=np.float16,
                    shape=(TRAIN_DOCS*96, model.config.n_embd))
            packed = value[0].half().cpu().numpy()
            if not np.isfinite(packed).all():
                raise ValueError("nonfinite calibration response")
            arrays[key][96*i:96*(i+1)] = packed
    for a in arrays.values():
        a.flush()
    files = {p.name: dict(sha256=digest(p), bytes=p.stat().st_size) for p in sorted(args.scratch.glob("*.npy"))}
    if sum(f["bytes"] for f in files.values()) > 600*2**20:
        raise ValueError("calibration exceeded the disk budget")
    sync(args.device)
    result = dict(revision=REV, wiki_revision=ref[0]["wiki_revision"], train_sha256=TRAIN_HASH,
        manifest_sha256=digest(args.manifest), reference_sha256=digest(args.reference),
        protocol_sha256=digest(args.protocol), documents=manifest, positions=TRAIN_DOCS*96,
        torch=str(torch.__version__), transformers=transformers.__version__, device=torch.musa.get_device_name(),
        sign_seed=SIGN_SEED, max_center_relative=max(center_errors), files=files, seconds=perf_counter()-started)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "train", "manifest", "reference", "protocol", "scratch", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", default="musa")
    collect(parser.parse_args())
