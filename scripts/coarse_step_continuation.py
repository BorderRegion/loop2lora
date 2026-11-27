"""Check whether the four-step adapted recurrent state can be advanced by the stock core."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from candidate_branch_capture import document_data, unpack
from candidate_margins import FourBit
from causal_control import REV, TRAIN_HASH
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights, WEIGHTS
from midpoint_response import token_digest
from return_head import coda


DEPTHS = (4, 5, 6, 8)
SHIFTS = (0, 1, 2, 4)


def per_token_kl(teacher, output):
    return (teacher.exp() * (teacher - output)).sum(-1)


def capture_document(model, e, h0, freq, teacher, labels, keep, banks, phase):
    def advance(h, start, end, bank, gains):
        saved = {}
        with banks[bank]():
            for t in range(start, end + 1):
                gain = gains[t - 1] if t <= len(gains) else 1.
                h = step(model, h, e if gain == 1. else e * gain, freq, t)
                saved[t] = h
        return saved

    def readout(h):
        return coda(model, h, freq)[0].index_select(0, keep).log_softmax(-1)

    row = {}
    def measure(name, lp):
        row[name + "__top"] = lp.argmax(-1).cpu().numpy().astype(np.int32)
        row[name + "__nll"] = (-lp.gather(1, labels[:, None])[:, 0]).cpu().numpy()
        row[name + "__kl"] = per_token_kl(teacher, lp).cpu().numpy()

    stock = advance(h0, 1, 12, "U", ())
    native = {t: readout(stock[t]) for t in range(4, 13)}
    for t in DEPTHS:
        measure(f"U_unit_{t}", native[t])
    del stock
    stock_phase = advance(h0, 1, 8, "U", phase)
    merged_phase = advance(h0, 1, 8, "M", phase)
    merged_unit = advance(h0, 1, 8, "M", ())
    for t in DEPTHS:
        for name, states in (("U_phase", stock_phase), ("M_phase", merged_phase), ("M_unit", merged_unit)):
            measure(f"{name}_{t}", readout(states[t]))
    mixed = advance(merged_phase[4], 5, 8, "U", phase)
    for t in DEPTHS:
        lp = readout(merged_phase[4] if t == 4 else mixed[t])
        if t > 4:
            measure(f"M4U_{t}", lp)
        for s in SHIFTS:
            row[f"shift_{t}_{s}"] = per_token_kl(native[t + s], lp).cpu().numpy()
    for start in (2, 4):
        end = start + 4
        reverse = advance(stock_phase[start], start + 1, end, "M", phase)
        measure(f"U{start}M_{end}", readout(reverse[end]))
    return row


@torch.inference_mode()
def main(args):
    start = perf_counter()
    cap = read(args.capture)
    ref = np.load(args.reference, allow_pickle=False)
    setup = cap[0]
    if (cap[-1]["kind"] != "complete" or setup["revision"] != REV or setup["merged_sha256"] != WEIGHTS
            or digest(args.train) != TRAIN_HASH or digest(args.books) != setup["books_sha256"]
            or digest(args.assets / "test.parquet") != setup["test_sha256"]
            or setup["hashes"][str(args.reference)] != digest(args.reference)):
        raise ValueError("Calibration assets or evaluation panel changed")
    model, tok = load_model(args.assets / "huginn", "musa")
    model.requires_grad_(False)
    if float(model.config.test_time_noise) != 0:
        raise ValueError("Unexpected noise during continuation")
    merged = MergedWeights(model, args.checkpoint)
    stock = FourBit(model)
    with merged.apply():
        adapted = FourBit(model)
    @contextmanager
    def adapted_bank():
        with merged.apply(), adapted.apply():
            yield
    banks = {"U": stock.apply, "M": adapted_bank}
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "capture.jsonl").open("x", buffering=1) as manifest:
        def emit(**row):
            manifest.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"], train_sha=TRAIN_HASH,
             wiki_test_sha=setup["test_sha256"], books_sha=setup["books_sha256"], merged_sha=WEIGHTS,
             gains=setup["schedule"], shifts=SHIFTS, card=torch.musa.get_device_name(),
             torch=str(torch.__version__), transformers=transformers.__version__,
             hashes={str(p): digest(p) for p in (args.capture, args.reference, args.protocol, Path(__file__))})
        for rec, (domain, i, meta, ids) in zip(cap[1:-1], document_data(args, tok), strict=True):
            if domain == "fit":
                continue
            path = args.features / rec["file"]
            if ((domain, i, meta, token_digest(ids)) != (rec["domain"], rec["i"], rec["meta"], rec["token_sha256"])
                    or digest(path) != rec["raw_sha256"]):
                raise ValueError("Mismatched prefix or saved teacher state")
            mask = (ref["domain"] == domain) & (ref["document"] == i)
            valid = domain == "validation"
            at = np.arange(len(ids) - 1) if valid else ref["position"][mask]
            keep = torch.as_tensor(at, device="musa")
            ids = ids.to("musa")
            pos = torch.arange(len(ids) - 1, device="musa")
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(ids[None, :-1], position_ids=pos)
            h0 = initial(model, e, rec["seed"])
            with np.load(path, allow_pickle=False) as old:
                teacher = model.lm_head(unpack(old["teacher"], "musa")).float().index_select(0, keep).log_softmax(-1)
            labels = ids[1:].index_select(0, keep)
            row = capture_document(model, e, h0, freq, teacher, labels, keep, banks, setup["schedule"])
            row.update(domain=np.full(len(at), domain), document=np.full(len(at), i, dtype=np.int16),
                       position=at.astype(np.int16), teacher=teacher.argmax(-1).cpu().numpy().astype(np.int32),
                       target=labels.cpu().numpy().astype(np.int32))
            max_delta = 0.
            if not valid:
                np.testing.assert_array_equal(row["teacher"], ref["teacher_top"][mask])
                np.testing.assert_array_equal(row["target"], ref["target"][mask])
                pairs = [(f"U_unit_{t}", f"q4_{t}") for t in DEPTHS]
                pairs += [("M_phase_4", "merged_q4_phase"), ("M_unit_4", "merged_q4_unit")]
                for new, prior in pairs:
                    np.testing.assert_array_equal(row[new + "__top"], ref[prior + "__top"][mask])
                    for metric in ("__kl", "__nll"):
                        delta = float(np.max(np.abs(row[new + metric] - ref[prior + metric][mask])))
                        max_delta = max(max_delta, delta)
                if max_delta > 2e-5:
                    raise ValueError(f"Archived endpoint losses differ by {max_delta}")
            rows.append(row)
            peak = torch.musa.max_memory_allocated()
            if peak > 24 * 2**30:
                raise MemoryError("Registered card budget exceeded")
            emit(kind="document", domain=domain, i=i, seed=rec["seed"], meta=meta,
                 token_sha=rec["token_sha256"], teacher_file_sha=rec["raw_sha256"],
                 positions=len(at), max_reference_error=max_delta)
        total = sum(len(row["target"]) for row in rows)
        if total != 1664 or len(rows) != 36:
            raise ValueError(f"Incomplete capture: {total} positions in {len(rows)} documents")
        dest = args.out / "positions.npz"
        with dest.open("xb") as f:
            np.savez_compressed(f, **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
        sync("musa")
        emit(kind="complete", positions=total, seconds=perf_counter() - start,
             peak_bytes=peak, rows_sha=digest(dest), rows_bytes=dest.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "train", "books", "checkpoint", "capture", "reference", "features", "protocol", "out"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
