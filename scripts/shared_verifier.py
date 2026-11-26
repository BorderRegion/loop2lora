"""Measure greedy draft opportunities when the previous token verifies on the late KV plane."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import pass_once
from layer_history import REV, digest
from natural_decode import prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


POPCOUNT = np.array([x.bit_count() for x in range(256)], dtype=np.uint8)


def support_bitmap(reader):
    """Store the eight individual word choices in each byte, including partial local blocks."""
    far = torch.stack([reader.selected[l][:, len(reader.near)::8] for l in range(24)])
    blocks = (far // 8).to(torch.int16).cpu().numpy()
    bitmap = np.zeros((*blocks.shape[:2], len(reader.positions) // 8), dtype=np.uint8)
    np.put_along_axis(bitmap, blocks, 255, axis=-1)
    bitmap[:, :, :2] = 255
    bitmap[:, :, reader.local // 8:reader.pos // 8] = 255
    bitmap[:, :, reader.pos // 8] = (1 << (reader.pos % 8 + 1)) - 1
    return bitmap


def fork_step(model, bank, reader, token, position):
    bank.pos = int(position.item())
    reader.begin(bank.pos)
    inputs = model.model.embed_tokens(token.reshape(1, 1))
    rotary = model.model.rotary_emb(inputs, position[None])
    first = pass_once(model, inputs, bank, position, rotary, 0)
    late = pass_once(model, first, bank, position, rotary, 3)
    second = pass_once(model, first, bank, position, rotary, 1)
    third = pass_once(model, second, bank, position, rotary, 2)
    fourth = pass_once(model, third, bank, position, rotary, 3)
    if reader.count != 120:
        raise ValueError("incomplete native or fork visits")
    # Single-row heads retain the numerics of the existing greedy target.
    return [model.lm_head(h)[0, 0].float().log_softmax(-1).cpu() for h in (second, late, fourth)]


def top_and_gap(logp):
    scores = logp.topk(2).values
    return dict(top=int(logp.argmax()), margin=float(scores[0] - scores[1]))


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    wide, core = read(args.wide), read(args.core)
    if any(rows[0]["revision"] != REV for rows in (wide, core)):
        raise ValueError("different model")
    documents = {r["name"]: r for r in wide if r["kind"] == "document"}
    controls = {(r["i"], r["j"], r["arm"]): r for rows, arm in ((wide, "shared4096"), (core, "shared2"))
                for r in rows if r["kind"] == "token" and r["arm"] == arm and r["j"] < 4}
    prefix = wide[0]["prefix"]
    model, tokenizer, source = load_ouro(args.ouro, args.device)
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")

        write(kind="setup", revision=REV, torch=str(torch.__version__), prefix=prefix,
              eos=tokenizer.eos_token_id, limit=63, remote_words=4096)
        for i, (name, offset, cpu) in enumerate(source_ids(args, tokenizer)):
            tick = perf_counter()
            record = documents[name]
            if digest(cpu) != record["token_sha256"] or offset != record["char_offset"]:
                raise ValueError("different text")
            if not (args.snapshots / f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
                raise FileNotFoundError("missing paid prefix")
            ids = cpu.to(args.device)
            bank = prefill(model, source, ids[:prefix], len(ids), args.device, snapshot_dir=args.snapshots)
            bank.fixed_width = True
            means = BlockMeans(bank, keys_only=True)
            reader = SharedReader("shared4096", means, None, len(ids), model.config.num_attention_heads, args.device)
            positions = torch.arange(len(ids), device=args.device)
            write(kind="document", i=i, name=name, char_offset=offset, token_sha256=digest(cpu),
                  start_token=int(cpu[prefix]), heads=model.config.num_attention_heads)
            outputs = []
            last_support = None
            with patch.object(source, "eager_attention_forward", reader):
                for j in range(4):
                    pos = prefix + j
                    early, _, target = fork_step(model, bank, reader, ids[pos], positions[pos:pos+1])
                    for arm, actual in (("shared2", early), ("shared4096", target)):
                        r = controls[i, j, arm]
                        error = abs(-float(actual[int(cpu[pos+1])]) - r["nll"])
                        if int(actual.argmax()) != r["top"] or error > .0001:
                            raise ValueError("original text control changed")
                        write(kind="control", i=i, j=j, arm=arm, top=r["top"], nll_diff=error)
                for j in range(63):
                    pos = prefix + j
                    early, late, target = fork_step(model, bank, reader, ids[pos], positions[pos:pos+1])
                    support = support_bitmap(reader)
                    width = len(reader.near) + 4096
                    if (POPCOUNT[support].sum(axis=-1) != width).any():
                        raise ValueError("sparse width mismatch")
                    shared = None
                    if last_support is not None:
                        shared = POPCOUNT[support & last_support].sum(axis=-1).tolist()
                    last_support = support
                    target_id = int(target.argmax())
                    write(kind="token", i=i, j=j, token=int(ids[pos]), target=target_id,
                          early=top_and_gap(early), late=top_and_gap(late), width=width, shared=shared)
                    outputs.append(target)
                    ids[pos+1] = target_id
                    if target_id == tokenizer.eos_token_id:
                        break
            # Causal prefix stays pristine. Each live suffix first-pass block is refreshed
            # when it becomes history again, and each current target KV is overwritten.
            reference, _ = run_arm(model, source, bank, ids[:prefix+len(outputs)+1], prefix,
                                   "shared4096", args.device, reader)
            captured = torch.stack(outputs)
            logp_errors = (reference - captured).abs().amax(dim=-1)
            same = torch.equal(reference.argmax(-1), captured.argmax(-1))
            if not same or not torch.isfinite(logp_errors).all() or float(logp_errors.max()) > .001:
                raise ValueError("fork changed native four-loop greedy output")
            elapsed = perf_counter() - tick
            write(kind="document_complete", i=i, seconds=elapsed, max_reference_errors=logp_errors.tolist(),
                  exact_target_tokens=same, ends_at_eos=int(captured[-1].argmax()) == tokenizer.eos_token_id)
            print(name, len(outputs), round(elapsed, 2), flush=True)
            del bank, means, reader, reference, captured, outputs
            if args.device == "musa":
                torch.musa.empty_cache()
            if i == 0 and elapsed > 70:
                write(kind="gate", reason="first book exceeded 70 seconds")
                break
        write(kind="complete", seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "wide", "core", "snapshots", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="musa")
    main(parser.parse_args())
