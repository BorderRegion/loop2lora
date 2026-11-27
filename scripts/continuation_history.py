"""Separate current state and strict-past KV effects in two authentic post-anchor loops."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from candidate_branch_capture import unpack
from candidate_margins import FourBit, documents
from causal_control import REV
from delayed_secants import attention_history
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights, WEIGHTS
from midpoint_response import token_digest
from quantized_membership_capture import selected_metrics
from return_head import coda


def continuations(model, e, state, freq, merged, adapted, stock, gains, audited):
    with merged.apply(), adapted.apply():
        for t, g in enumerate(gains[:-1], 1):
            state = step(model, state, e * g, freq, t)
        with attention_history() as anchor:
            h4 = step(model, state, e * gains[-1], freq, 4)
    def tail(h, history=None, checks=None):
        with attention_history(history, checks) as bank:
            logits = coda(model, h, freq)[0]
        return logits, bank
    shallow, c4 = tail(h4)
    actual, donors = h4, []
    with stock.apply():
        for t in (5, 6):
            with attention_history() as kv:
                actual = step(model, actual, e, freq, t)
            donors.append(kv)
        deep, c6 = tail(actual)
        result = {"shallow": shallow, "deep": deep}
        checks = [] if audited else None
        result["shallow_deep_coda"] = tail(h4, c6, checks)[0]
        result["deep_shallow_coda"] = tail(actual, c4, checks)[0]
        if not torch.equal(tail(h4, c4)[0], shallow) or not torch.equal(tail(actual, c6)[0], deep):
            raise ValueError("Same-source Coda replay changes scores")
        for mode in ("old", "new_k", "new_v", "same"):
            h = h4
            for t, fresh in zip((5, 6), donors, strict=True):
                bank = [(nk if mode in ("new_k", "same") else ok, nv if mode in ("new_v", "same") else ov)
                        for (ok, ov), (nk, nv) in zip(anchor, fresh, strict=True)]
                with attention_history(bank, checks):
                    h = step(model, h, e, freq, t)
            if mode == "same":
                if not torch.equal(h, actual):
                    raise ValueError("Same-source full Core replay changes the latent")
                continue
            result[mode + "_own_coda"] = tail(h)[0]
            if mode == "old":
                result["old_shallow_coda"] = tail(h, c4, checks)[0]
                result["old_deep_coda"] = tail(h, c6, checks)[0]
    return result, checks


@torch.inference_mode()
def main(args):
    start = perf_counter()
    docs = read(args.panel)
    setup = read(args.previous)
    if (docs[0]["revision"] != REV or setup[0]["revision"] != REV or setup[0]["merged_sha"] != WEIGHTS
            or setup[-1]["rows_sha"] != digest(args.rows) or digest(args.books) != setup[0]["books_sha"]
            or digest(args.assets / "test.parquet") != setup[0]["wiki_test_sha"]):
        raise ValueError("Panel or fixed baseline differs")
    source = {(r["domain"], r["i"]): r for r in docs if r["kind"] == "document"}
    ref = np.load(args.rows, allow_pickle=False)
    model, tok = load_model(args.assets / "huginn", "musa")
    model.requires_grad_(False)
    stock = FourBit(model)
    merged = MergedWeights(model, args.checkpoint)
    with merged.apply():
        adapted = FourBit(model)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.out / "capture.jsonl").open("x", buffering=1) as log:
        def emit(**row):
            log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup[0]["wiki_revision"],
             wiki_test_sha=setup[0]["wiki_test_sha"], books_sha=setup[0]["books_sha"], merged_sha=WEIGHTS,
             gains=setup[0]["gains"], torch=str(torch.__version__), card=torch.musa.get_device_name(),
             hashes={str(p): digest(p) for p in (args.panel, args.previous, args.rows, args.protocol, Path(__file__))})
        for domain, i, meta, ids in documents(args, tok):
            doc = source[domain, i]
            path = args.teachers / doc["teacher_file"]
            ix = (ref["domain"] == domain) & (ref["document"] == i)
            if (meta != doc["meta"] or token_digest(ids) != doc["token_sha256"] or digest(path) != doc["teacher_sha256"]
                    or ref["position"][ix].tolist() != doc["positions"]):
                raise ValueError("Causal prefix or teacher differs")
            pos = torch.arange(len(ids) - 1, device="musa")
            keep = torch.tensor(doc["positions"], device="musa")
            freq = model.freqs_cis.index_select(1, pos)
            ids = ids.to("musa")
            labels = ids[1:][keep]
            e, _ = model.embed_inputs(ids[None, :-1], position_ids=pos)
            h0 = initial(model, e, doc["seed"])
            with np.load(path, allow_pickle=False) as raw:
                teacher = unpack(np.ascontiguousarray(raw["bits"][:, 2]), "musa").float().log_softmax(-1)
            scores, checks = continuations(model, e, h0, freq, merged, adapted, stock, setup[0]["gains"], i == 0)
            values = {arm: selected_metrics(v[keep], teacher, labels) for arm, v in scores.items()}
            row = {f"{arm}__{key}": v for arm, result in values.items() for key, v in result.items()}
            row.update({k: ref[k][ix] for k in ("domain", "document", "position", "target", "teacher")})
            np.testing.assert_array_equal(teacher.argmax(-1).cpu().numpy(), row["teacher"])
            np.testing.assert_array_equal(labels.cpu().numpy(), row["target"])
            delta = 0.
            for arm, name in (("shallow", "M_phase_4"), ("deep", "M4U_6")):
                np.testing.assert_array_equal(row[arm + "__top"], ref[name + "__top"][ix])
                for metric in ("__kl", "__nll"):
                    delta = max(delta, float(np.abs(row[arm + metric] - ref[name + metric][ix]).max()))
            if delta > 2e-5:
                raise ValueError(f"Native reference differs by {delta}")
            results.append(row)
            peak = torch.musa.max_memory_allocated()
            if peak > 22 * 2**30:
                raise MemoryError("Registered active memory limit exceeded")
            emit(kind="document", domain=domain, i=i, seed=doc["seed"], meta=meta, token_sha=doc["token_sha256"],
                 teacher_sha=doc["teacher_sha256"], native_error=delta, direct_prefix_checks=checks or [])
        dest = args.out / "positions.npz"
        n = sum(len(r["teacher"]) for r in results)
        if n != 896:
            raise ValueError("Incomplete history panel")
        with dest.open("xb") as f:
            np.savez_compressed(f, **{k: np.concatenate([r[k] for r in results]) for k in results[0]})
        sync("musa")
        emit(kind="complete", positions=n, seconds=perf_counter() - start, peak_bytes=peak, rows_sha=digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "books", "checkpoint", "panel", "previous", "rows", "teachers", "protocol", "out"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
