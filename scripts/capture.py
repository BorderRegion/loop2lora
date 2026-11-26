"""Capture one teacher orbit per article, reusing it across all calibration arms."""

import argparse
import json
from pathlib import Path
import time

import torch
import transformers

from huginn_runtime import article_panel, initial, load_model, step


@torch.inference_mode()
def main(args):
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    if model.config.test_time_noise:
        raise ValueError("this experiment assumes deterministic eval after state initialization")
    panel = article_panel(args.assets / (args.split + ".parquet"), tokenizer, args.length,
                          args.calibration + args.evaluation, args.seed)
    args.scratch.mkdir(parents=True, exist_ok=True)
    pos = torch.arange(args.length, device=args.device)
    frequencies = model.freqs_cis.index_select(1, pos)
    started = time.perf_counter()
    with args.manifest.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        write(kind="setup", split=args.split, length=args.length, seed=args.seed,
              calibration=args.calibration, evaluation=args.evaluation, torch=str(torch.__version__),
              transformers=transformers.__version__, device=args.device, dtype=str(model.transformer.wte.weight.dtype))
        for i, (doc, ids) in enumerate(panel):
            token_ids = ids[:-1].unsqueeze(0).to(args.device)
            embeds, _ = model.embed_inputs(token_ids, position_ids=pos)
            state = initial(model, embeds, args.seed + i)
            first = state
            saved = {"e": embeds[0].cpu(), "ids": ids}
            for depth in range(1, 17):
                state = step(model, state, embeds, frequencies, depth)
                if depth in (2, 3, 4, 8, 12, 16):
                    saved[f"h{depth}"] = state[0].cpu()
            if i == 0:
                official = model(input_ids=token_ids, position_ids=pos, input_states=first, num_steps=16).logits
                manual = model.predict_from_latents(state, position_ids=pos).logits
                err = (official - manual).abs().max().item()
                write(kind="native_check", max_logit_difference=err)
                if err > 1e-5:
                    raise RuntimeError(f"native logits differ by {err}")
            torch.save(saved, args.scratch / f"{i:04d}.pt")
            write(kind="article", i=i, partition="calibration" if i < args.calibration else "evaluation", **doc)
            if i % 8 == 7:
                print(f"captured {i + 1}/{len(panel)}", flush=True)
        write(kind="complete", seconds=time.perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--device", default="musa")
    p.add_argument("--split", default="validation")
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--calibration", type=int, default=32)
    p.add_argument("--evaluation", type=int, default=16)
    p.add_argument("--seed", type=int, default=261126)
    main(p.parse_args())
