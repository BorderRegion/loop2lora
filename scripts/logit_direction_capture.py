"""Save two early native Huginn readouts for a full-vocabulary reachability audit."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

from candidate_margins import documents, fingerprint
from causal_control import REV
from huginn_runtime import initial, load_model, step, sync
from return_head import coda


@torch.inference_mode()
def capture(args):
    started = perf_counter()
    rows = [json.loads(line) for line in args.reference.read_text().splitlines()]
    setup = rows[0]
    if (rows[-1]["kind"] != "complete" or setup["revision"] != REV
            or fingerprint(args.assets / "test.parquet") != setup["wiki_test_sha256"]
            or fingerprint(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("model or panel differs from E114")
    docs = {(r["corpus"], r["i"]): r for r in rows if r["kind"] == "document"}
    controls = {(r["corpus"], r["i"], r["arm"]): r["chosen"] for r in rows if r["kind"] == "arm"}
    torch.set_num_threads(8)
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    args.scratch.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", buffering=1) as out:
        def emit(**values):
            out.write(json.dumps(values, allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"],
             wiki_test_sha256=setup["wiki_test_sha256"], pg19_panel_sha256=setup["pg19_panel_sha256"],
             reference_sha256=fingerprint(args.reference), torch=str(torch.__version__),
             transformers=transformers.__version__, device=torch.musa.get_device_name())
        words = 0
        saved_bytes = 0
        for corpus, index, meta, cpu in documents(args, tokenizer):
            doc = docs[corpus, index]
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if (meta != doc["meta"] or token_hash != doc["token_sha256"]
                    or cpu[1:].tolist() != doc["labels"]):
                raise ValueError("token window differs from E114")
            ids = cpu.to(args.device)
            positions = torch.arange(len(ids) - 1, device=args.device)
            freqs = model.freqs_cis.index_select(1, positions)
            embeds, _ = model.embed_inputs(ids[None, :-1], position_ids=positions)
            state = initial(model, embeds, doc["seed"])
            early = {}
            for depth in range(1, 9):
                state = step(model, state, embeds, freqs, depth)
                if depth not in (3, 4, 5, 6, 8):
                    continue
                logits = coda(model, state, freqs)[0]
                if depth >= 4 and logits.argmax(-1).tolist() != controls[corpus, index, f"bf{depth}"]:
                    raise ValueError(f"native choices differ at {corpus} {index} depth {depth}")
                if depth in (3, 4):
                    native = logits.bfloat16()
                    if not torch.equal(native.float(), logits):
                        raise ValueError("BF16 storage changes native logits")
                    early[depth] = native.cpu()
            name = f"{corpus}-{index:02d}.pt"
            path = args.scratch / name
            with path.open("xb") as bank:
                torch.save(early, bank)
            words += len(positions)
            saved_bytes += path.stat().st_size
            emit(kind="document", corpus=corpus, i=index, seed=doc["seed"],
                 token_sha256=token_hash, positions=len(positions), scratch_name=name,
                 score_sha256=fingerprint(path))
        sync(args.device)
        if words != 3584 or len(docs) != 24 or saved_bytes > 1.1 * 2**30:
            raise ValueError("unexpected panel size or temporary storage")
        emit(kind="complete", positions=words, disk_bytes=saved_bytes, seconds=perf_counter() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "books", "reference", "scratch", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", default="musa")
    capture(parser.parse_args())
