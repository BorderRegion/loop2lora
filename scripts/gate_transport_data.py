"""Collect paired current-token FFN inputs and responses on separate calibration articles."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from causal_control import REV
from delayed_secants import measure_core
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read

TRAIN_DOCS = 96
LENGTH = 96
WIDTH = 5280


@torch.inference_mode()
def capture(args):
    start = perf_counter()
    torch.set_num_threads(4)
    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    manifest = json.loads(args.manifest.read_text())
    refs = read(args.reference)
    if bank["rev"] != REV or bank["manifest"] != manifest or refs[0]["revision"] != REV:
        raise ValueError("calibration checkpoint or manifests differ")
    heldout_hashes = {r["token_sha256"] for r in refs if r["kind"] == "document"}
    eval_titles = {r["meta"]["article"] for r in refs if r["kind"] == "document" and r["corpus"] == "wiki_test"}
    rows = bank["rows"][:TRAIN_DOCS]
    identities = [hashlib.sha256(row["ids"].numpy().astype("<i8").tobytes()).hexdigest() for row in rows]
    if (identities != [r["sha256"] for r in manifest[:TRAIN_DOCS]] or heldout_hashes.intersection(identities)
            or len(set(identities)) != TRAIN_DOCS or any(r["article"] in eval_titles for r in manifest[:TRAIN_DOCS])):
        raise ValueError("calibration inputs are duplicated or overlap with evaluation")
    model, _ = load_model(args.assets / "huginn", args.device)
    freq = model.freqs_cis[:, :LENGTH]
    args.scratch.mkdir(exist_ok=False)
    shape = (TRAIN_DOCS * LENGTH, WIDTH)
    arrays = {(l, name): np.lib.format.open_memmap(args.scratch/f"{name}{l}.npy", mode="w+", dtype="float16", shape=shape)
              for l in range(4) for name in ("input", "output")}
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        e, h4 = (torch.stack([r[key] for r in group]).to(args.device) for key in ("e", "h4"))
        h5 = step(model, h4, e, freq, 5)
        _, actual, kv = measure_core(model, h5, e, freq, 6)
        _, guess, _ = measure_core(model, h4, e, freq, 6, kv)
        for layer in range(4):
            a, b = actual[2*layer+1], guess[2*layer+1]
            for name, delta in (("input", a.source.float()-b.source.float()),
                                ("output", a.value.float()-b.value.float())):
                value = delta.flatten(0, 1).half().cpu().numpy()
                if not np.isfinite(value).all():
                    raise ValueError("nonfinite calibration data")
                arrays[layer, name][i*LENGTH:(i+len(group))*LENGTH] = value
    for matrix in arrays.values():
        matrix.flush()
    sync(args.device)
    files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(args.scratch.glob("*.npy"))}
    result = dict(revision=REV, wiki_revision=refs[0]["wiki_revision"], device=torch.musa.get_device_name(),
                  torch=str(torch.__version__), documents=identities, calibration_positions=shape[0],
                  hidden=shape[1], files=files, seconds=perf_counter()-start,
                  reference_sha256=digest(args.reference), protocol_sha256=digest(args.protocol),
                  bank_sha256=digest(args.bank), manifest_sha256=digest(args.manifest))
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "bank", "manifest", "reference", "protocol", "scratch", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="musa")
    capture(p.parse_args())
