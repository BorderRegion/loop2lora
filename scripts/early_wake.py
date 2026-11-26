"""Compare single-token proposal and full-depth verification schedules on frozen Huginn."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
import transformers

from decode import ContiguousKV, run_token, starts
from huginn_runtime import article_panel, load_model, step, sync


ARITHMETIC = [
    "A baker makes 48 rolls. She puts a quarter of them aside, then packs the rest into bags of six. How many bags does she fill? Work through the arithmetic.\nAnswer:",
    "A cyclist travels 18 kilometers in the first hour and half that distance in the second. She then rides another 7 kilometers. What is the total distance? Explain briefly.\nAnswer:",
]
ARMS = ["raw", "serial", "early", "early_dynamic", "late", "lead", "latest"]
LATE_PROPOSAL = {"late", "lead", "latest", "late_latest"}


@dataclass
class Token:
    pos: int
    embed: torch.Tensor
    state: torch.Tensor
    depth: int = 0
    guess: int | None = None


class Histories:
    """Separate true depth slots from proposals; a rollback only moves contiguous frontiers."""

    def __init__(self, model, cache, shallow, prefix, depth, stride, mode):
        self.native = cache.tensors
        self.npre = len(model.transformer.prelude)
        self.layers = len(model.transformer.core_block)
        self.stride = stride
        self.mode = mode
        self.ends = {i: prefix - 1 for i in self.native}
        self.private = {}
        for i, buffers in self.native.items():
            if i < 0:
                if mode.startswith("early"):
                    self.private[i] = shallow.tensors[i]
                elif mode != "serial":
                    self.private[i] = tuple(torch.empty_like(x) for x in buffers)
            elif i >= self.npre + (depth - stride) * self.layers and mode in LATE_PROPOSAL:
                self.private[i] = tuple(torch.empty_like(x) for x in buffers)
        self.private_ends = {i: prefix - 1 for i in self.private}

    def truncate(self, pos):
        for ends in (self.ends, self.private_ends):
            for slot in ends:
                ends[slot] = min(ends[slot], pos)

    def history(self, slot, pos, true):
        if true:
            return [(*self.native[slot], 0, pos + 1)]
        if slot < 0 and self.mode.startswith("early"):
            return [(*self.private[slot], 0, pos + 1)]
        boundary = min(self.ends[slot] + 1, pos)
        spans = [(*self.native[slot], 0, boundary)]
        if slot < 0 or self.mode not in ("latest", "late_latest"):
            return spans + [(*self.private[slot], boundary, pos + 1)]
        # An earlier layer at the same phase is usable only up to its actually computed position.
        source = slot - self.layers * self.stride
        while boundary < pos and source >= self.npre:
            stop = min(self.ends[source] + 1, pos)
            if stop > boundary:
                spans.append((*self.native[source], boundary, stop))
                boundary = stop
            source -= self.layers * self.stride
        return spans + [(*self.private[slot], boundary, pos + 1)]

    @contextmanager
    def route(self, rows, coda=False):
        # All linear operations run in one matrix. Each live query sees its own chronological history.
        original = F.scaled_dot_product_attention
        layer = 0

        def attend(q, k, v, *args, **kwargs):
            nonlocal layer
            slots = []
            for index, (true, pos, depth) in enumerate(rows):
                slot = -1 - layer if coda else self.npre + (depth - 1) * self.layers + layer
                slots.append(slot)
                ends, store = (self.ends, self.native) if true else (self.private_ends, self.private)
                if ends[slot] != pos - 1:
                    raise RuntimeError(f"noncontiguous write: {self.mode} {true=} {slot=} {pos=} end={ends[slot]}")
                keys, values = store[slot]
                keys[:, :, pos:pos + 1].copy_(k[:, :, index:index + 1])
                values[:, :, pos:pos + 1].copy_(v[:, :, index:index + 1])
                ends[slot] = pos
            outputs = []
            for index, ((true, pos, _), slot) in enumerate(zip(rows, slots)):
                spans = self.history(slot, pos, true)
                keys = [key[:, :, left:right] for key, _, left, right in spans]
                values = [value[:, :, left:right] for _, value, left, right in spans]
                keys = keys[0].contiguous() if len(keys) == 1 else torch.cat(keys, dim=2)
                values = values[0].contiguous() if len(values) == 1 else torch.cat(values, dim=2)
                outputs.append(original(q[:, :, index:index + 1].contiguous(), keys, values, is_causal=False))
            if q.size(2) > len(rows):
                outputs.append(torch.zeros_like(q[:, :, len(rows):]))
            layer += 1
            return torch.cat(outputs, dim=2) if len(outputs) > 1 else outputs[0]

        F.scaled_dot_product_attention = attend
        try:
            yield
        finally:
            F.scaled_dot_product_attention = original
        expected = sum(i < 0 for i in self.native) if coda else self.layers
        if layer != expected:
            raise RuntimeError(f"expected {expected} routed layers, saw {layer}")


class Decoder:
    def __init__(self, model, cache, shallow, states, prefix, depth, stride, mode):
        self.model, self.cache, self.states = model, cache, states
        self.prefix, self.depth, self.stride = prefix, depth, stride
        self.device = states[0].device
        self.mode = mode
        self.bank = Histories(model, cache, shallow, prefix, depth, stride, mode)
        self.core_width = 0 if mode == "early_dynamic" else depth // stride + 1
        self.coda_width = 0 if mode == "early_dynamic" else 2
        self.pos = torch.arange(cache.capacity, device=self.device)

    def pack(self, rows, states, width, embeds=None):
        positions = [pos for _, pos, _ in rows]
        if width > len(rows):
            pad = width - len(rows)
            positions += [positions[0]] * pad
            states = states + [states[0].expand(-1, pad, -1)]
            if embeds is not None:
                embeds = embeds + [embeds[0].expand(-1, pad, -1)]
        freqs = self.model.freqs_cis.index_select(1, torch.tensor(positions, device=self.device))
        x = torch.cat(states, dim=1)
        with self.bank.route(rows, coda=embeds is None):
            if embeds is None:
                pred = self.model.predict_from_latents(x, cache_position=torch.tensor(positions, device=self.device))
                return pred.logits[0, :len(rows)].argmax(-1).tolist()
            out = step(self.model, x, torch.cat(embeds, dim=1), freqs, 1)
        return list(out[:, :len(rows)].split(1, dim=1))

    def token(self, pos, word):
        self.cache.length = pos
        self.cache.begin(1)
        x = torch.tensor([[word]], device=self.device)
        e, _ = self.model.embed_inputs(x, cache_position=self.pos[pos:pos + 1], past_key_values=self.cache)
        return Token(pos, e, self.states[pos - self.prefix + 1])

    def serial(self, first, count, eos):
        words, word = [], first
        for i in range(count):
            tok = self.token(self.prefix + i, word)
            for d in range(1, self.depth + 1):
                tok.state, = self.pack([(True, tok.pos, d)], [tok.state], self.core_width, [tok.embed])
            word, = self.pack([(True, tok.pos, self.depth)], [tok.state], self.coda_width)
            words.append(word)
            if word == eos:
                break
        return words, []

    def generate(self, first, count, eos):
        words, queue, events = [], [], []
        t, k, mode = self.depth, self.stride, self.mode
        while len(words) < count and (not words or words[-1] != eos):
            next_word = queue[-1].guess if queue else (words[-1] if words else first)
            new = None
            native = list(queue)
            if len(words) + len(queue) < count and (not queue or next_word != eos):
                new = self.token(self.prefix + len(words) + len(queue), next_word)
                if mode not in ("late", "late_latest"):
                    native.append(new)
                queue.append(new)
            private = new is not None and mode in LATE_PROPOSAL
            if private:
                hint = new.state
            for j in range(1, k + 1):
                rows = [(True, tok.pos, tok.depth + 1) for tok in native]
                hidden = [tok.state for tok in native]
                embeds = [tok.embed for tok in native]
                if private:
                    rows.append((False, new.pos, t - k + j))
                    hidden.append(hint)
                    embeds.append(new.embed)
                out = self.pack(rows, hidden, self.core_width, embeds)
                for tok, h in zip(native, out):
                    tok.state, tok.depth = h, tok.depth + 1
                if private:
                    hint = out[-1]
            done = queue[0] if queue[0].depth == t else None
            rows, hidden = [], []
            if done:
                rows.append((True, done.pos, t))
                hidden.append(done.state)
            if new:
                rows.append((False, new.pos, k))
                hidden.append(hint if private else new.state)
            picks = self.pack(rows, hidden, self.coda_width) if rows else []
            if new:
                new.guess = picks[-1]
            event = dict(new=None if new is None else new.pos, guess=None if new is None else new.guess,
                         core_rows=len(native) + int(private), coda_rows=len(rows))
            if done:
                actual = picks[0]
                words.append(actual)
                queue.pop(0)
                event.update(verified=done.pos, proposal=done.guess, actual=actual,
                             discarded=len(queue) if actual != done.guess else 0)
                if actual != done.guess:
                    queue.clear()
                    self.bank.truncate(done.pos)
            events.append(event)
        return words, events


def raw_decode(model, cache, states, prefix, depth, first, count, eos):
    words, word = [], first
    cache.length = prefix
    for i in range(count):
        x = torch.tensor([[word]], device=states[0].device)
        p = torch.tensor([prefix + i], device=x.device)
        word = int(run_token(model, x, states[i + 1], p, cache, depth).argmax())
        words.append(word)
        if word == eos:
            break
    return words, []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panels(args, tokenizer):
    previous = [json.loads(line) for line in args.exclusions.read_text().splitlines()]
    exclude = {row["meta"]["article"] for row in previous if row.get("kind") == "document"
               and row["corpus"] == "wiki_test"}
    wiki = article_panel(args.assets / "test.parquet", tokenizer, 64, 2, 145017, exclude)
    panel = [(dict(domain="wiki", **meta), window[:-1].tolist()) for meta, window in wiki]
    for prompt in ARITHMETIC:
        ids = tokenizer.backend_tokenizer.encode(prompt, add_special_tokens=False).ids
        panel.append((dict(domain="arithmetic", prompt=prompt), ids))
    return panel


@torch.inference_mode()
def main(args, panel_provider=panels, decoder_class=Decoder, arms=ARMS, seed_base=145100):
    if args.depth % args.stride or args.depth <= args.stride:
        raise ValueError("depth must be a multiple of stride and exceed stride")
    model, tokenizer = load_model(args.assets / "huginn", args.device)
    if getattr(model.config, "test_time_noise", False):
        raise ValueError("depth-specific runtime noise is unsupported")
    panel = panel_provider(args, tokenizer)
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        emit(kind="setup", model="tomg-group-umd/huginn-0125",
             model_revision="bb6621b65e90b6a4b9b29ef88dc83866d450470c",
             wiki_revision="b08601e04326c79dfdd32d625aee71d232d685c3",
             sha256={name: sha(args.assets / name) for name in
                     ("test.parquet", "huginn/config.json", "huginn/raven_modeling_minimal.py", "huginn/tokenizer.json")},
             torch=str(torch.__version__), transformers=transformers.__version__, device=args.device,
             hardware=torch.musa.get_device_name(0) if args.device == "musa" else args.device,
             depth=args.depth, stride=args.stride, count=args.tokens, eos=tokenizer.eos_token_id)
        for i in args.docs:
            meta, prompt = panel[i]
            p, seed = len(prompt), seed_base + i
            ids = torch.tensor([prompt], device=args.device)
            pos = torch.arange(p, device=args.device)
            states = starts(model, p, args.tokens, seed)
            cache, shallow = ContiguousKV(p + args.tokens), ContiguousKV(p + args.tokens)
            shallow_state = []
            def capture(depth, old, new, e):
                if depth == args.stride:
                    shallow_state.append(new)
                return new
            sync(args.device)
            start = time.perf_counter()
            first = int(run_token(model, ids, states[0], pos, cache, args.depth, capture).argmax())
            sync(args.device)
            prefill = time.perf_counter() - start
            start = time.perf_counter()
            shallow.begin(p)
            model.predict_from_latents(shallow_state[0], cache_position=pos, past_key_values=shallow)
            sync(args.device)
            extra = time.perf_counter() - start
            emit(kind="prompt", i=i, seed=seed, ids=prompt, first=first, prefill_s=prefill, shallow_coda_s=extra, **meta)
            rotation = i * 2 % len(arms)
            order = arms[rotation:] + arms[:rotation]
            # Warm both matrix shapes and the attention router on the same prefix, then rewind the cache frontiers.
            warm = Decoder(model, cache, shallow, states, p, args.depth, args.stride, "lead")
            warm.generate(first, 1, tokenizer.eos_token_id)
            del warm
            for arm in order:
                decoder = None if arm == "raw" else decoder_class(model, cache, shallow, states, p, args.depth, args.stride, arm)
                sync(args.device)
                start = time.perf_counter()
                if first == tokenizer.eos_token_id:
                    words, events = [], []
                elif arm == "raw":
                    words, events = raw_decode(model, cache, states, p, args.depth, first, args.tokens, tokenizer.eos_token_id)
                elif arm == "serial":
                    words, events = decoder.serial(first, args.tokens, tokenizer.eos_token_id)
                else:
                    words, events = decoder.generate(first, args.tokens, tokenizer.eos_token_id)
                sync(args.device)
                elapsed = time.perf_counter() - start
                emit(kind="arm", i=i, arm=arm, seconds=elapsed, words=words, events=events)
                print(f"doc {i} {arm}: {len(words)} verified in {elapsed:.3f}s", flush=True)
                del decoder
            del cache, shallow
        emit(kind="complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="musa")
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--docs", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--exclusions", type=Path, default=Path("evidence/114/margins.jsonl"))
    main(parser.parse_args())
