"""Capture the stock four-bit trajectory with the original unit input at every depth."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from antithetic_loop_capture import head_input
from candidate_margins import FourBit
from causal_control import REV, TRAIN_HASH
from folded_gate_capture import packed
from future_step_model import document
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from quantized_membership_capture import selected_metrics


@torch.inference_mode()
def main(args):
    start = perf_counter()
    past, ref_log = read(args.source), read(args.reference_log)
    if (past[0]["revision"] != REV or past[0]["train_sha"] != TRAIN_HASH
            or past[-1]["positions"] != 12032 or ref_log[-1]["rows_sha"] != digest(args.reference)):
        raise ValueError("Different source, panel or model")
    ref = np.load(args.reference, allow_pickle=False)
    model, _ = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    quant = FourBit(model)
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    positions, checked, size = 0, 0, 0
    with (args.out/"capture.jsonl").open("x", buffering=1) as out, quant.apply():
        def emit(**r):
            out.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
        emit(kind="setup", **{k:past[0][k] for k in ("revision","wiki_revision","train_sha","test_sha","pg_sha")},
             core="stock group-coded four-bit", gain=1, torch=str(torch.__version__),
             transformers=transformers.__version__, card=torch.musa.get_device_name(),
             hashes={str(p):digest(p) for p in (args.source,args.reference,args.reference_log,args.protocol,Path(__file__))})
        for rec in past[1:-1]:
            src = document(args.old, rec, ("e","bf8","label"))
            e = src["e"][None].to("musa")
            n = e.shape[1]
            freq = model.freqs_cis[:, :n]
            h = initial(model, e, rec["seed"])
            raw = dict(e=packed(src["e"]), bf8=packed(src["bf8"]), label=src["label"].numpy().astype(np.int32))
            mask = (ref["domain"]==rec["domain"]) & (ref["document"]==rec["i"])
            at = torch.tensor(ref["position"][mask].astype(np.int64), device="musa")
            if len(at):
                y = model.lm_head(src["bf8"].to("musa")).float()[at].log_softmax(-1)
                lab = src["label"].to("musa")[at]
                np.testing.assert_array_equal(y.argmax(-1).cpu().numpy(),ref["teacher"][mask])
                np.testing.assert_array_equal(lab.cpu().numpy(),ref["target"][mask])
            err = 0.
            for t in range(1,9):
                h = step(model, h, e, freq, t)
                if t<4:
                    continue
                raw[f"h{t}"] = packed(h[0])
                if t>=6 or len(at):
                    feature = head_input(model,h,freq)[0]
                    if t>=6:
                        raw[f"y{t}"] = packed(feature)
                    if len(at) and t in (4,5,6,8):
                        values = selected_metrics(model.lm_head(feature).float()[at],y,lab)
                        prefix = f"U_unit_{t}__"
                        np.testing.assert_array_equal(values["top"],ref[prefix+"top"][mask])
                        for k in ("nll","kl"):
                            err = max(err,float(np.abs(values[k]-ref[prefix+k][mask]).max()))
            if err>2e-5:
                raise ValueError(f"Stock path reference error {err}")
            path = args.scratch/rec["file"]
            with path.open("xb") as f:
                np.savez(f, **raw)
            positions += n
            checked += len(at)
            size += path.stat().st_size
            peak = torch.musa.max_memory_allocated()
            if peak>26*2**30 or size>1.7*2**30 or perf_counter()-start>110:
                raise RuntimeError("Capture exceeded registered budget")
            emit(kind="document", **{k:rec[k] for k in ("domain","i","seed","meta","token_sha","positions","file")},
                 sha=digest(path), reference_positions=len(at), reference_error=err)
        if (positions,checked)!=(12032,1664):
            raise ValueError("Incomplete reference coverage")
        sync("musa")
        emit(kind="complete", positions=positions, checked=checked, seconds=perf_counter()-start,
             bytes=size, peak_bytes=peak)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","source","old","reference_log","reference","protocol","scratch","out"):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
