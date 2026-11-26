"""Time a cold prompt and greedy continuation with the full prefix KV allocated directly on device."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from huginn_runtime import sync
from layer_history import REV, digest
from natural_decode import NaturalBank
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import FirstLoop, source_ids


def fused(module, q, k, v, mask, scaling, dropout=0., **kwargs):
    if mask is not None or dropout or q.shape[2] != k.shape[2]:
        raise ValueError("causal fused prefill needs aligned query and key positions")
    output = torch.ops.aten._scaled_dot_product_attention_flash_musa(
        q, k, v, None, 0., True, False, scale=scaling)[0]
    return output.transpose(1, 2).contiguous(), None


def prefill(model, source, ids, capacity, backend, keep):
    bank = NaturalBank(len(ids), capacity)
    bank.fixed_width = True
    attention = fused if backend == "musa_flash" else FirstLoop(len(ids), selected_layers=())

    def capture(module, q, k, v, mask, scaling, **kwargs):
        if module.layer_idx != len(bank.buffers) % 24:
            raise ValueError("incorrect layer order")
        current = []
        for tensor in (k, v):
            storage = tensor.new_empty((1, tensor.shape[1], capacity, tensor.shape[-1]))
            storage[:, :, :len(ids)].copy_(tensor)
            storage[:, :, len(ids):].zero_()
            current.append(storage)
        bank.buffers.append(current)
        return attention(module, q, k, v, mask, scaling, **kwargs)

    with patch.object(source, "eager_attention_forward", capture):
        _, states, _ = model.model(input_ids=ids[None], attention_mask={"full_attention": None}, use_cache=False)
    if len(bank.buffers) != 96:
        raise ValueError("missing four-loop prefix KV")
    logits = model.lm_head(states[-1][0, -keep:])
    return bank, logits


def check_kernel(model, source, short, device):
    tick = perf_counter()
    bank, logits = prefill(model, source, short, len(short)+64, "blocked", 64)
    reference = logits.float().log_softmax(-1)
    del bank, logits
    sync(device)
    blocked_seconds = perf_counter() - tick
    tick = perf_counter()
    try:
        bank, logits = prefill(model, source, short, len(short)+64, "musa_flash", 64)
        observed = logits.float().log_softmax(-1)
        kl = (reference.exp() * (reference-observed)).sum(-1)
        if not torch.isfinite(kl).all():
            return dict(eligible=False, reason="nonfinite fused output", blocked_seconds=blocked_seconds)
        avg = float(kl.mean())
        agreement = float((reference.argmax(-1) == observed.argmax(-1)).float().mean())
        return dict(eligible=avg <= .005 and agreement >= .90, kl=avg, max_kl=float(kl.max()),
                    top_agreement=agreement, blocked_seconds=blocked_seconds,
                    fused_seconds=perf_counter()-tick)
    except (RuntimeError, NotImplementedError) as exc:
        return dict(eligible=False, reason=str(exc).splitlines()[0][:400], blocked_seconds=blocked_seconds)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    wide = read(args.wide)
    if wide[0]["revision"] != REV:
        raise ValueError("different model")
    documents = {r["name"]: r for r in wide if r["kind"] == "document"}
    prefix = wide[0]["prefix"]
    model, tokenizer, source = load_ouro(args.ouro, args.device)
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")

        write(kind="setup", revision=REV, torch=str(torch.__version__), prefix=prefix, eos=tokenizer.eos_token_id,
              wide=4096, max_outputs=64, device=torch.musa.get_device_name())
        for i, (name, offset, cpu) in enumerate(source_ids(args, tokenizer)):
            ref = documents[name]
            if digest(cpu) != ref["token_sha256"] or offset != ref["char_offset"]:
                raise ValueError("different document")
            ids = cpu.to(args.device)
            if i == 0:
                tick = perf_counter()
                check = check_kernel(model, source, ids[:1024], args.device)
                sync(args.device)
                check_seconds = perf_counter()-tick
                write(kind="check", seconds=check_seconds, **check)
                print("short check", check, flush=True)
                if check_seconds > 30:
                    write(kind="gate", reason="short check exceeded 30 seconds")
                    break
                backend = "musa_flash" if check["eligible"] else "blocked"
            positions = torch.arange(len(ids), device=args.device)
            torch.musa.empty_cache()
            torch.musa.reset_peak_memory_stats()
            sync(args.device)
            tick = perf_counter()
            bank, first = prefill(model, source, ids[:prefix], len(ids), backend, 1)
            current = first[0].argmax().reshape(1, 1)
            first_id = int(current)
            sync(args.device)
            after_prefill = perf_counter()
            values, milliseconds = [first_id], []
            if first_id != tokenizer.eos_token_id:
                # Only the first recurrent plane is used by the shared support directory.
                shallow = SimpleNamespace(prefix=prefix, buffers=bank.buffers[:24])
                directory = BlockMeans(shallow, keys_only=True)
                reader = SharedReader("shared4096", directory, None, len(ids), model.config.num_attention_heads,
                                      args.device)
                sync(args.device)
                after_index = perf_counter()
                with patch.object(source, "eager_attention_forward", reader):
                    for j in range(63):
                        step = perf_counter()
                        pos = prefix + j
                        bank.pos = pos
                        reader.begin(pos)
                        logit = decode(model, bank, current, positions[pos:pos+1], 4)
                        if reader.count != 96:
                            raise ValueError("incomplete decode")
                        current = logit.argmax().reshape(1, 1)
                        token = int(current)
                        values.append(token)
                        sync(args.device)
                        milliseconds.append((perf_counter()-step)*1000)
                        if token == tokenizer.eos_token_id:
                            break
                stage_end = perf_counter()
                dir_bytes = directory.bytes()
                del reader, directory, shallow
            else:
                after_index = stage_end = after_prefill
                dir_bytes = 0
            total = stage_end - tick
            fixed = after_index - tick
            write(kind="document", i=i, name=name, char_offset=offset, token_sha256=digest(cpu), backend=backend,
                  prefill_s=after_prefill-tick, directory_s=after_index-after_prefill,
                  directory_bytes=dir_bytes, decode_s=stage_end-after_index, total_s=total,
                  output=values, latency_ms=milliseconds, peak_bytes=torch.musa.max_memory_allocated(),
                  stops_at_eos=values[-1] == tokenizer.eos_token_id)
            print(name, backend, len(values), round(fixed, 3), round(total-fixed, 3), flush=True)
            del bank, first, current
            if i == 0 and (total > 75 or not check["eligible"] or total/fixed < 1.15):
                write(kind="gate", reason="first request resource, fused availability or whole-request ceiling")
                break
        write(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "wide", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="musa")
    main(parser.parse_args())
