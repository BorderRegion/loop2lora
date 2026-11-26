"""Compare recurrent budgets on a single-stream decoder with persistent contiguous KV."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import time

import torch

from huginn_runtime import article_panel, initial, load_model, step, sync


class ContiguousKV:
    def __init__(self, capacity, shared_rounds=None):
        self.capacity = capacity
        self.shared_rounds = shared_rounds
        self.length = 0
        self.tensors = {}

    def begin(self, count):
        self.start = self.length
        self.length += count
        if self.length > self.capacity:
            raise ValueError("cache capacity exceeded")

    def update(self, key, value, idx):
        idx = int(idx)
        if idx >= 2 and self.shared_rounds:
            idx = 2 + (idx - 2) % (4 * self.shared_rounds)
        if idx not in self.tensors:
            shape = (*key.shape[:-2], self.capacity, key.shape[-1])
            self.tensors[idx] = (key.new_empty(shape), value.new_empty(shape))
        k, v = self.tensors[idx]
        k[:, :, self.start:self.length].copy_(key)
        v[:, :, self.start:self.length].copy_(value)
        # MUSA 5.2 SDPA requires dense head strides for a partially filled cache.
        return k[:, :, :self.length].contiguous(), v[:, :, :self.length].contiguous()

    def bytes(self):
        return sum(x.numel() * x.element_size() for kv in self.tensors.values() for x in kv)


def run_token(model, ids, state, pos, cache, depth, updater=None):
    cache.begin(ids.shape[-1])
    e, _ = model.embed_inputs(ids, cache_position=pos, past_key_values=cache)
    freq = model.freqs_cis.index_select(1, pos)
    for t in range(1, depth + 1):
        new = step(model, state, e, freq, t, cache)
        state = new if updater is None else updater(t, state, new, e)
    return model.predict_from_latents(state, cache_position=pos, past_key_values=cache).logits[:, -1]


def starts(model, prefix, following, seed):
    zeros = model.transformer.wte.weight.new_empty(1, prefix, model.config.n_embd)
    first = initial(model, zeros, seed)
    return [first] + [model.initialize_state(zeros[:, :1]) for _ in range(following)]


def native_check(model, ids, device, depth, shared):
    source = import_module(type(model).__module__)
    reference = source.HuginnDynamicCache(lookup_strategy=f"compress-s{4*shared}" if shared else "full")
    candidate = ContiguousKV(10, shared)
    states = starts(model, 8, 2, 8611)
    errs, kls = [], []
    for j, h in enumerate(states):
        left, right = (0, 8) if j == 0 else (7+j, 8+j)
        pos = torch.arange(left, right, device=device)
        x = ids[:, left:right]
        native = model(input_ids=x, input_states=h, num_steps=depth, past_key_values=reference,
                       cache_position=pos).logits[:, -1]
        ours = run_token(model, x, h, pos, candidate, depth)
        a, b = native.log_softmax(-1), ours.log_softmax(-1)
        errs.append((ours-native).abs().max().item())
        kls.append((a.exp() * (a-b)).sum().item())
    return dict(depth=depth, shared=shared, max_logit=errs, kl=kls)


@torch.inference_mode()
def main(args):
    model, tok = load_model(args.assets / "huginn", args.device)
    panel = article_panel(args.assets / "test.parquet", tok, max(args.lengths) + args.tokens + 2,
                          args.articles, 4770)
    configs = {"full16": (16, None), "share16": (16, 8), "native8": (8, None)}
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        write(kind="setup", config=configs, lengths=args.lengths, tokens=args.tokens, articles=args.articles,
              panel=[doc for doc, _ in panel], torch=str(torch.__version__))
        short = panel[0][1][None, :10].to(args.device)
        for name, (depth, shared) in configs.items():
            check = native_check(model, short, args.device, depth, shared)
            write(kind="native_check", arm=name, **check)
            if max(check["kl"]) > .001:
                raise ValueError(f"reference divergence: {check}")
        for i, (_, window) in enumerate(panel):
            for length in args.lengths:
                ids = window[None].to(args.device)
                n = args.tokens + 1
                states = starts(model, length, n, 53300 + i)
                positions = [torch.arange(length, device=args.device)] + [
                    torch.tensor([length + j], device=args.device) for j in range(n)]
                arms = list(configs)
                if i % 2:
                    arms.reverse()
                for name in arms:
                    depth, shared = configs[name]
                    cache = ContiguousKV(length + n, shared)
                    times = []
                    for j, (h, pos) in enumerate(zip(states, positions)):
                        x = ids[:, :length] if j == 0 else ids[:, length+j-1:length+j]
                        sync(args.device)
                        start = time.perf_counter()
                        logits = run_token(model, x, h, pos, cache, depth)
                        sync(args.device)
                        times.append(1000 * (time.perf_counter() - start))
                    write(kind="timing", i=i, length=length, arm=name, prefill_ms=times[0],
                          warm_decode_ms=times[1], decode_ms=times[2:], slots=len(cache.tensors),
                          cache_bytes=cache.bytes(), last_top=int(logits.argmax()))
                    del cache
                print(f"finished article {i}, prefix {length}", flush=True)
        write(kind="complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="musa")
    p.add_argument("--lengths", nargs="+", type=int, default=[128, 512])
    p.add_argument("--tokens", type=int, default=12)
    p.add_argument("--articles", type=int, default=2)
    main(p.parse_args())
