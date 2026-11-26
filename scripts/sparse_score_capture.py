"""Capture the prespecified quarter of Huginn score rows for CPU sparse-support certification."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from candidate_margins import documents
from causal_control import REV
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from return_head import coda
from sparse_score_bound import positions


@torch.inference_mode()
def run(args):
    start = perf_counter()
    original, manifest = read(args.reference), read(args.panel)
    setup = original[0]
    if (setup["revision"] != REV or original[-1]["positions"] != 3584 or setup["reference_sha256"] != digest(args.panel)
            or digest(args.assets / "test.parquet") != setup["wiki_test_sha256"] or digest(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("unexpected materials")
    docs = {(r["corpus"], r["i"]): r for r in manifest if r["kind"] == "document"}
    controls = {(r["corpus"],r["i"],r["arm"]): r["chosen"] for r in original if r["kind"] == "arm"}
    torch.set_num_threads(6)
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    args.scratch.mkdir(exist_ok=True, parents=True)
    disk = count = 0
    with args.output.open("x", buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"], reference_sha256=digest(args.reference),
             panel_sha256=digest(args.panel), wiki_test_sha256=setup["wiki_test_sha256"], pg19_panel_sha256=setup["pg19_panel_sha256"],
             torch=str(torch.__version__), transformers=transformers.__version__, device=torch.musa.get_device_name())
        for corpus, i, meta, cpu in documents(args, tokenizer):
            doc = docs[corpus,i]
            fingerprint = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if fingerprint != doc["token_sha256"] or meta != doc["meta"]:
                raise ValueError("changed source tokens")
            pos = torch.arange(len(cpu)-1, device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(cpu[None,:-1].to(args.device), position_ids=pos)
            h = initial(model, e, doc["seed"])
            selected = positions(fingerprint, len(pos))
            keep = torch.tensor(selected, device=args.device)
            saved = []
            for depth in range(1,9):
                h = step(model, h, e, freq, depth)
                if depth in (3,4,8):
                    v = coda(model,h,freq)[0]
                    if depth != 3 and v.argmax(1).tolist() != controls[corpus,i,f"native{depth}"]:
                        raise ValueError("native outputs disagree")
                    v = v.index_select(0,keep)
                    bits = v.to(torch.bfloat16)
                    if not torch.equal(bits.float(), v):
                        raise ValueError("score packing is lossy")
                    saved.append(bits.cpu().view(torch.int16).numpy().view(np.uint16))
            path = args.scratch / f"{corpus}-{i:02d}.npz"
            with path.open("xb") as out:
                np.savez(out, bits=np.stack(saved, axis=1))
            count += len(selected)
            disk += path.stat().st_size
            emit(kind="document", corpus=corpus, i=i, token_sha256=fingerprint, seed=doc["seed"], positions=selected,
                 file=path.name, file_sha256=digest(path))
        sync(args.device)
        if count != 896 or disk > 370 * 2**20:
            raise ValueError("unexpected storage or positions")
        emit(kind="complete", positions=count, disk_bytes=disk, seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","reference","panel","scratch","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="musa")
    run(parser.parse_args())
