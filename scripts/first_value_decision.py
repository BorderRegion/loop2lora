"""Isolate the one future history value site directly determined by the four-loop state."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from candidate_margins import FourBit
from causal_control import REV
from delayed_secants import attention_history
from future_step_model import document
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights
from quantized_membership_capture import selected_metrics
from return_head import coda


def first_value(model, h4, e):
    block = model.transformer.core_block[0]
    injection = model.transformer.adapter
    if injection.bias is not None or float(model.config.test_time_noise) != 0:
        raise ValueError("Value expression includes an unregistered bias or noise")
    a = injection(torch.cat((h4, e), dim=-1))
    attn = block.attn
    weight = attn.Wqkv.weight[sum(attn.chunks[:2]):]
    return F.linear(block.norm_1(a), weight).unflatten(-1, (attn.n_kv_heads, attn.head_dim)).transpose(1, 2)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    cap, old = read(args.capture), read(args.previous)
    ref = np.load(args.rows, allow_pickle=False)
    if (cap[0]["revision"] != REV or old[0]["revision"] != REV or old[-1]["rows_sha"] != digest(args.rows)
            or cap[0]["gains"] != old[0]["gains"] or cap[0]["merged_sha"] != old[0]["merged_sha"]):
        raise ValueError("Changed donor or reference")
    model, _ = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    stock = FourBit(model)
    merged = MergedWeights(model, args.checkpoint)
    with merged.apply():
        adapted = FourBit(model)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.out/"capture.jsonl").open("x", buffering=1) as log:
        def emit(**r):
            log.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
        emit(kind="setup", revision=REV, wiki_revision=cap[0]["wiki_revision"], pg_sha=cap[0]["pg_sha"],
             wiki_test_sha=cap[0]["test_sha"], merged_sha=cap[0]["merged_sha"], torch=str(torch.__version__),
             card=torch.musa.get_device_name(), hashes={str(p): digest(p) for p in
             (args.capture, args.previous, args.rows, args.protocol, Path(__file__))})
        for rec in cap[1:-1]:
            domain, i = rec["domain"], rec["i"]
            if domain not in ("wiki_test", "pg19"):
                continue
            data = document(args.scratch, rec, ("e","h3","h4","bf8","label"))
            e, h3, h4 = [data[k][None].to("musa") for k in ("e","h3","h4")]
            freq = model.freqs_cis[:, :e.shape[1]]
            with merged.apply(), adapted.apply(), attention_history() as anchor:
                reproduced = step(model, h3, e*cap[0]["gains"][3], freq, 4)
            if not torch.equal(h4, reproduced):
                raise ValueError("Anchor changed")
            ix = (ref["domain"] == domain) & (ref["document"] == i)
            at = torch.from_numpy(ref["position"][ix].astype(np.int64)).to("musa")
            teacher = model.lm_head(data["bf8"].to("musa")).float()[at].log_softmax(-1)
            labels = data["label"].to("musa")[at]
            estimates = {}
            with stock.apply():
                donors, h = [], h4
                for t in (5, 6):
                    with attention_history() as kv:
                        h = step(model, h, e, freq, t)
                    donors.append(kv)
                calculated = first_value(model, h4, e)
                reference = donors[0][0][1]
                relative = float((calculated.float()-reference.float()).norm() / reference.float().norm())
                if relative > .001:
                    raise ValueError(f"Direct physical value source mismatch {relative}")
                for name in ("old", "first", "others", "all"):
                    h = h4
                    for index, fresh in enumerate(donors):
                        bank = []
                        for layer, ((ok, ov), (_, nv)) in enumerate(zip(anchor, fresh, strict=True)):
                            first = index == 0 and layer == 0
                            take = name == "all" or (name == "first" and first) or (name == "others" and not first)
                            bank.append((ok, nv if take else ov))
                        with attention_history(bank):
                            h = step(model, h, e, freq, 5+index)
                    estimates[name] = selected_metrics(coda(model, h, freq)[0][at], teacher, labels)
            row = {f"{name}__{k}": v for name, er in estimates.items() for k, v in er.items()}
            row.update({k: ref[k][ix] for k in ("domain","document","position","teacher","target")})
            np.testing.assert_array_equal(row["teacher"], teacher.argmax(-1).cpu().numpy())
            np.testing.assert_array_equal(row["target"], labels.cpu().numpy())
            error = 0.
            for name, prev in (("old","old_own_coda"), ("all","new_v_own_coda")):
                np.testing.assert_array_equal(row[name+"__top"], ref[prev+"__top"][ix])
                for k in ("__kl","__nll"):
                    error = max(error, float(np.abs(row[name+k] - ref[prev+k][ix]).max()))
            if error > 2e-5:
                raise ValueError("Donor controls differ")
            rows.append(row)
            peak = torch.musa.max_memory_allocated()
            if peak > 22*2**30:
                raise MemoryError("Registered memory budget exceeded")
            emit(kind="document", domain=domain, i=i, token_sha=rec["token_sha"], seed=rec["seed"], positions=len(at),
                 value_relative=relative, baseline_error=error)
        dest = args.out/"positions.npz"
        total = sum(len(r["target"]) for r in rows)
        if total != 896:
            raise ValueError("Incomplete original position panel")
        with dest.open("xb") as f:
            np.savez_compressed(f, **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
        sync("musa")
        emit(kind="complete", positions=total, seconds=perf_counter()-start, peak_bytes=peak, rows_sha=digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","checkpoint","capture","scratch","previous","rows","protocol","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
