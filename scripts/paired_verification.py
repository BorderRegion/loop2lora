"""Generate greedily with adjacent tokens at different real recurrent depths sharing each weight call."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import pass_once
from huginn_runtime import sync
from layer_history import REV, digest
from natural_decode import prefill
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


class PairPorts:
    def __init__(self, bank, new, previous):
        self.bank = bank
        self.readers = (new, previous)

    def update(self, key, value, layer_idx, cache_kwargs):
        for lane, reader in enumerate(self.readers):
            if reader.count % 24 != layer_idx or key.shape[2] != 2:
                raise ValueError("paired row does not address its own logical layer")
            for dst, x in zip(self.bank.buffers[reader.count], (key, value), strict=True):
                dst[:, :, reader.pos:reader.pos + 1].copy_(x[:, :, lane:lane + 1])
        return key, value

    def attend(self, module, q, k, v, mask, scaling, **kwargs):
        outputs = []
        for lane, reader in enumerate(self.readers):
            key, value = self.bank.buffers[reader.count]
            out, _ = reader(module, q[:, :, lane:lane + 1], key, value, mask, scaling, **kwargs)
            outputs.append(out)
        return torch.cat(outputs, dim=1), None


def check_addresses():
    bank = SimpleNamespace(buffers=[[torch.full((1, 1, 7, 1), -500 - s) for _ in range(2)] for s in range(96)])
    class ReadBack:
        def __init__(self, count, pos):
            self.count, self.pos = count, pos
        def __call__(self, module, q, k, v, mask, scaling, **kwargs):
            return (q+k[:,:,self.pos:self.pos+1]-v[:,:,self.pos:self.pos+1]).transpose(1,2), None
    new, old = ReadBack(7, 4), ReadBack(55, 3)
    ports = PairPorts(bank, new, old)
    for step in (0, 1):
        x = torch.tensor([31 + step, 10 + step]).reshape(1, 1, 2, 1)
        ports.update(x, -x, 7, {})
        out, _ = ports.attend(None, x, x, -x, None, 1.)
        if out.flatten().tolist() != (3*x).flatten().tolist():
            raise ValueError("paired attention consumed another lane's key, value or query")
        for j, r in enumerate(ports.readers):
            k, v = bank.buffers[r.count]
            actual = int(x.flatten()[j])
            if int(k[0, 0, r.pos, 0]) != actual or int(v[0, 0, r.pos, 0]) != -actual:
                raise ValueError("lane contents swapped")
            if any(int(k[0, 0, i, 0]) != -500-r.count for i in range(7) if i != r.pos):
                raise ValueError("incorrect past or future write")
            r.count += 24
    # A rejected draft is overwritten at its original absolute position and shallow depth.
    new.count, old.count = 7, 55
    ports.update(torch.tensor([93, 10]).reshape(1, 1, 2, 1), torch.tensor([-93, -10]).reshape(1, 1, 2, 1), 7, {})
    if int(bank.buffers[7][0][0, 0, 4]) != 93 or int(bank.buffers[55][0][0, 0, 3]) != 10:
        raise ValueError("redo changed the other lane")


def one_lane(model, source, bank, reader, h, at, depths):
    bank.pos = reader.pos
    rotary = model.model.rotary_emb(h, at[None])
    with patch.object(source, "eager_attention_forward", reader):
        for d in depths:
            h = pass_once(model, h, bank, at, rotary, d)
    return h


def two_lanes(model, source, bank, new, previous, new_h, prior_h, at):
    h = torch.cat((new_h, prior_h), dim=1)
    rotary = model.model.rotary_emb(h, at[None])
    ports = PairPorts(bank, new, previous)
    with patch.object(source, "eager_attention_forward", ports.attend):
        for _ in range(2):
            h = pass_once(model, h, ports, at, rotary, 0)
    if new.count != 48 or previous.count != 96:
        raise ValueError("incomplete draft or verification")
    return h[:, :1], h[:, 1:]


def split_matmuls():
    native = torch.nn.Linear.forward
    def separate(layer, x):
        if x.ndim == 3 and x.shape[:2] == (1, 2):
            return torch.cat(tuple(native(layer, x[:, i:i+1].contiguous()) for i in range(2)), dim=1)
        return native(layer, x)
    return patch.object(torch.nn.Linear, "forward", separate)


def generate(model, source, bank, means, start_token, size, eos, device, mode):
    positions = torch.arange(bank.capacity, device=device)
    readers = [SharedReader("shared4096", means, None, bank.capacity, model.config.num_attention_heads, device)
               for _ in range(2)]
    output = []
    def embedding(token):
        return model.model.embed_tokens(torch.tensor([[token]], device=device))
    def head(h):
        scores = model.lm_head(h)[0, 0]
        return scores, int(scores.float().argmax())
    def draft(pos, token, reader):
        reader.begin(pos)
        h = one_lane(model, source, bank, reader, embedding(token), positions[pos:pos+1], (0, 1))
        return h, head(h)[1]
    sync(device)
    tick = perf_counter()
    token, pos = start_token, bank.prefix
    prior, new = readers
    if mode != "serial":
        prior_h, guess = draft(pos, token, prior)
    for j in range(size):
        redo = False
        if mode == "serial":
            prior.begin(pos)
            h = one_lane(model, source, bank, prior, embedding(token), positions[pos:pos+1], range(4))
            scores, chosen = head(h)
        elif j+1 == size:
            h = one_lane(model, source, bank, prior, prior_h, positions[pos:pos+1], (2, 3))
            scores, chosen = head(h)
        else:
            new.begin(pos+1)
            h, finished = two_lanes(model, source, bank, new, prior, embedding(guess), prior_h,
                                    positions[pos:pos+2].flip(0))
            scores, chosen = head(finished)
            if chosen != eos:
                if chosen != guess:
                    redo = True
                    h, next_guess = draft(pos+1, chosen, new)
                else:
                    _, next_guess = head(h)
                prior, new = new, prior
                prior_h, guess = h, next_guess
        sync(device)
        elapsed = perf_counter() - tick
        output.append((chosen, elapsed, redo, scores.float().log_softmax(-1).cpu()))
        if chosen == eos:
            break
        tick = perf_counter()
        token, pos = chosen, pos+1
    return output


@torch.inference_mode()
def main(args):
    start = perf_counter()
    check_addresses()
    if args.check:
        print("independent depth and position writes passed")
        return
    torch.set_num_threads(8)
    trace = read(args.trace)
    if trace[0]["revision"] != REV or trace[0]["remote_words"] != 4096:
        raise ValueError("different target model")
    prefix = trace[0]["prefix"]
    model, tokenizer, source = load_ouro(args.ouro, args.device)
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, allow_nan=False)+"\n")
        emit(kind="setup", revision=REV, torch=str(torch.__version__), device=torch.musa.get_device_name(),
             prefix=prefix, count=32, width=4096, eos=tokenizer.eos_token_id)
        for i, (name, offset, cpu) in enumerate(source_ids(args, tokenizer)):
            clock = perf_counter()
            doc = next(r for r in trace if r["kind"] == "document" and r["name"] == name)
            expected = [r["target"] for r in trace if r["kind"] == "token" and r["i"] == doc["i"]][:32]
            if digest(cpu) != doc["token_sha256"] or offset != doc["char_offset"] or len(expected) != 32:
                raise ValueError("changed generation trajectory")
            ids = cpu.to(args.device)
            if not (args.snapshots / f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").exists():
                raise ValueError("the previously paid prompt is required")
            bank = prefill(model, source, ids[:prefix], len(ids), args.device, snapshot_dir=args.snapshots)
            bank.fixed_width = True
            means = BlockMeans(SimpleNamespace(prefix=prefix, buffers=bank.buffers[:24]), keys_only=True)
            token = int(cpu[prefix])
            def run(mode, n):
                with split_matmuls() if mode == "split" else nullcontext():
                    return generate(model, source, bank, means, token, n, tokenizer.eos_token_id, args.device, mode)
            for mode in ("serial", "paired"):
                run(mode, 4)
            order = ("paired", "serial") if i else ("serial", "paired")
            emit(kind="document", i=i, name=name, token_sha256=digest(cpu), start_token=token,
                 preparation_seconds=perf_counter()-clock, order=order)
            arms = {mode: run(mode, 32) for mode in order}
            ref, candidate = arms["serial"], arms["paired"]
            if [r[0] for r in ref] != expected:
                raise ValueError("ordinary serial generation differs from E059")
            mismatches = [j for j, (a, b) in enumerate(zip(ref, candidate)) if a[0] != b[0]]
            stop = mismatches[0] + 1 if mismatches else min(len(ref), len(candidate))
            if mismatches:
                # Flushing the last token alone changes its numerical geometry.
                # Execute one more token so the designated site remains packed whenever it was originally packed.
                arms["split"] = run("split", min(stop + 1, len(ref)))
            for mode, records in arms.items():
                shared_input = True
                for j, (top, seconds, redo, logits) in enumerate(records):
                    truth = ref[j][3]
                    kl = float((truth.exp() * (truth-logits)).sum()) if shared_input else None
                    emit(kind="token", i=i, mode=mode, j=j, top=top, ref=ref[j][0], seconds=seconds, redo=redo,
                         same_input=shared_input, kl=kl)
                    shared_input = shared_input and top == ref[j][0]
            del means, bank, arms, ref, candidate
            torch.musa.empty_cache()
            elapsed = perf_counter()-clock
            emit(kind="document_complete", i=i, seconds=elapsed, stop=stop)
            print(name, "first mismatch", mismatches[:1], "seconds", round(elapsed, 1), flush=True)
            if not i and elapsed > 55:
                break
        emit(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "trace", "snapshots"):
        p.add_argument(name, type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--device", default="musa")
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
