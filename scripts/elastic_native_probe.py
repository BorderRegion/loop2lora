"""Test page-batched attention and native projector replay on real loop states."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
import transformers

from decode import starts
from elastic_attention import DecodePages
from huginn_runtime import load_model


def sha_tensor(x):
    data = x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def mismatch(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError(f"unlike outputs {x.shape} {y.shape} {x.dtype} {y.dtype}")
    return int((x.contiguous().view(torch.int16) != y.contiguous().view(torch.int16)).sum())


class Capture:
    def __init__(self, modules, loops, layers, prelude):
        self.modules = modules
        self.loops = loops
        self.layers = layers
        self.prelude = prelude
        self.attentions = []
        self.projections = {name: [] for name in modules}

    @contextmanager
    def projections_at_depth(self):
        counts = dict.fromkeys(self.modules, 0)

        def hook(name):
            def save(module, args, result):
                counts[name] += 1
                if counts[name] in self.loops:
                    self.projections[name].append((args[0].detach().clone(), result.detach().clone()))
            return save

        handles = [mod.register_forward_hook(hook(name)) for name, mod in self.modules.items()]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def at_token(self, ouro=None):
        calls = 0
        wanted = {self.prelude + (d-1)*self.layers for d in self.loops}
        if ouro:
            native = ouro.eager_attention_forward

            def attend(module, q, k, v, mask, *args, **kwargs):
                nonlocal calls
                result = native(module, q, k, v, mask, *args, **kwargs)
                if calls in wanted:
                    if mask is not None and bool((mask[..., :k.size(2)] != 0).any()):
                        raise ValueError("unexpected mask on a captured short decode row")
                    self.attentions.append((q, k, v, result[0].transpose(1, 2)))
                calls += 1
                return result

            context = patch.object(ouro, "eager_attention_forward", attend)
        else:
            native = F.scaled_dot_product_attention

            def attend(q, k, v, *args, **kwargs):
                nonlocal calls
                result = native(q, k, v, *args, **kwargs)
                if calls in wanted:
                    self.attentions.append((q, k, v, result))
                calls += 1
                return result

            context = patch.object(F, "scaled_dot_product_attention", attend)
        with self.projections_at_depth(), context:
            yield


def huginn_rows(args, emit):
    model, _ = load_model(args.model_dir, "musa")
    source = import_module(type(model).__module__)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    prompts = {r["i"]: r for r in panel if r["kind"] == "prompt"}
    raw = {r["i"]: r["words"] for r in panel if r.get("arm") == "raw"}
    witnesses = [json.loads(l) for l in args.witnesses.read_text().splitlines()]
    block = model.transformer.core_block[0]
    modules = dict(qkv=block.attn.Wqkv, output=block.attn.proj, fc=block.mlp.fc, down=block.mlp.proj)
    cap = Capture(modules, (4, 13), len(model.transformer.core_block), len(model.transformer.prelude))
    for _, index, prompt_id in witnesses[0]["chosen"]:
        prompt = prompts[prompt_id]
        ids = torch.tensor([prompt["ids"]], device="musa")
        length = ids.size(1)
        initial = starts(model, length, panel[0]["count"], prompt["seed"])
        cache = source.HuginnDynamicCache(lookup_strategy="full")
        first = model(ids, input_states=initial[0], num_steps=16, past_key_values=cache,
                      cache_position=torch.arange(length, device="musa")).logits[:, -1]
        word = int(first.argmax())
        assert word == prompt["first"]
        for j in range(index + 1):
            pos = torch.tensor([length+j], device="musa")
            inp = torch.tensor([[word]], device="musa")
            if j == index:
                with cap.at_token():
                    scores = model(inp, input_states=initial[j+1], num_steps=16,
                                   past_key_values=cache, cache_position=pos).logits[:, -1]
            else:
                scores = model(inp, input_states=initial[j+1], num_steps=16,
                               past_key_values=cache, cache_position=pos).logits[:, -1]
            word = int(scores.argmax())
            if word != raw[prompt_id][j]:
                raise ValueError(f"published singleton diverged at request {prompt_id}, decode index {j}")
        witness = next(w for w in witnesses[1:] if w.get("i") == prompt_id)
        assert word == witness["raw_winner"]
        emit(kind="reference", request=prompt_id, depth=16, position=length+index,
             winner=word, archived_wide_winner=witness["fixed_winner"], logits_sha256=sha_tensor(scores))
    return model, cap, None


def ouro_rows(args, emit):
    from early_wake import ARITHMETIC
    from ouro_frontier import load_ouro
    from transformers.cache_utils import DynamicCache
    model, tokenizer, source = load_ouro(args.model_dir, "musa")
    block = model.model.layers[0]
    modules = dict(q=block.self_attn.q_proj, k=block.self_attn.k_proj, v=block.self_attn.v_proj,
                   output=block.self_attn.o_proj, gate=block.mlp.gate_proj,
                   up=block.mlp.up_proj, down=block.mlp.down_proj)
    cap = Capture(modules, (1, 4), len(model.model.layers), 0)
    prompts = list(ARITHMETIC)
    if args.extend_ouro_prompt:
        prompts[1] += "\nShow the distances in order before giving the total."
    for i, prompt in enumerate(prompts):
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to("musa")
        def prefill():
            cache = DynamicCache()
            cache.append_new_layers(95)
            result = model(ids, use_cache=True, past_key_values=cache, exit_at_step=3)
            return cache, result.logits[:, -1].argmax(-1, keepdim=True)
        cache, first = prefill()
        with cap.at_token(source):
            scores = model(first, use_cache=True, past_key_values=cache, exit_at_step=3).logits[:, -1]
        check_cache, check_first = prefill()
        check = model(check_first, use_cache=True, past_key_values=check_cache, exit_at_step=3).logits[:, -1]
        assert torch.equal(first, check_first) and torch.equal(scores, check)
        checked = 0
        assert len(cache.layers) == len(check_cache.layers) == 96
        for left, right in zip(cache.layers, check_cache.layers):
            for attr in ("keys", "values"):
                assert mismatch(getattr(left, attr), getattr(right, attr)) == 0
                checked += 1
        emit(kind="reference", request=i, depth=4, position=ids.size(1), input_sha256=sha_tensor(ids),
             winner=int(scores.argmax()), logits_sha256=sha_tensor(scores), repeated_kv_tensors=checked)
    return model, cap, (source.eager_attention_forward, block.self_attn)


def make_graph(fn):
    graph = torch.musa.MUSAGraph()
    torch.musa.synchronize()
    start = perf_counter()
    with torch.musa.graph(graph):
        outputs = fn()
    torch.musa.synchronize()
    capture_ms = (perf_counter()-start)*1000
    def replay():
        graph.replay()
        return outputs
    return replay, capture_ms


def timed(plans, expected, repeats, clear_before=None):
    captures = {}
    methods = dict(plans)
    for name, fn in plans.items():
        for _ in range(2):
            fn()
        try:
            replay, captures[name] = make_graph(fn)
            methods[name+"_graph"] = replay
        except (RuntimeError, NotImplementedError) as exc:
            captures[name] = str(exc)[:450]
    numeric = {}
    prices = {name: [] for name in methods}
    for name, fn in methods.items():
        if clear_before is not None:
            clear_before()
        out = fn()
        assert len(out) == len(expected)
        numeric[name] = [mismatch(x, y) for x, y in zip(out, expected)]
    names = list(methods)
    for i in range(repeats):
        order = names[i % len(names):] + names[:i % len(names)]
        if i % 2:
            order.reverse()
        for name in order:
            torch.musa.synchronize()
            before = perf_counter()
            methods[name]()
            torch.musa.synchronize()
            prices[name].append((perf_counter()-before)*1000)
    return dict(bf16_different=numeric, host_ms=prices, capture_ms=captures)


def attention_probe(cap, ouro, emit):
    for name, selection in (("one", [0]), ("same_length", [0, 1]),
                            ("mixed_length", [0, 1, 2, 3]), ("reordered", [3, 0, 2, 1])):
        rows = [cap.attentions[i] for i in selection]
        query = torch.cat([row[0] for row in rows])
        original = [r[3] for r in rows]
        paged = DecodePages([r[1] for r in rows], [r[2] for r in rows])
        def packed():
            paged.append()
            return paged.attend(query, paged.table, ouro).split(1)
        def singleton():
            if ouro:
                fn, mod = ouro
                return [fn(mod, q, k, v, None, scaling=mod.scaling)[0].transpose(1, 2) for q,k,v,_ in rows]
            return [F.scaled_dot_product_attention(q,k,v,is_causal=False) for q,k,v,_ in rows]
        result = timed(dict(single=singleton, pages=packed), original, 7)
        paged.append()
        wrong = paged.attend(query, paged.table.flip([0]), ouro)
        emit(kind="attention", layout=name, selected=selection, lengths=[r[1].size(2) for r in rows],
             elements=[t.numel() for t in original],
             wrong_history_diff=[mismatch(a,b) for a,b in zip(wrong.split(1),original)],
             gathered_kv_bytes=2*len(rows)*paged.max_length*rows[0][1].size(1)*rows[0][1].size(3)*2,
             **result)


def projector_probe(cap, emit):
    for name, mod in cap.modules.items():
        pairs = cap.projections[name]
        for width in (1, 2, 4):
            xs = [a for a,b in pairs[:width]]
            original = [b for a,b in pairs[:width]]
            batch = torch.cat(xs)
            streams = [torch.musa.Stream() for _ in xs]
            def consecutive():
                return [mod(x) for x in xs]
            def wide():
                return mod(batch).split(1)
            def concurrent():
                current = torch.musa.current_stream()
                outputs = []
                for x, stream in zip(xs, streams):
                    stream.wait_stream(current)
                    with torch.musa.stream(stream):
                        outputs.append(mod(x))
                for stream in streams:
                    current.wait_stream(stream)
                return outputs
            result = timed(dict(single=consecutive, wide=wide, concurrent=concurrent), original, 7)
            emit(kind="linear", name=name, width=width, weight_shape=list(mod.weight.shape),
                 elements_per_row=original[0].numel(), **result)


@torch.inference_mode()
def main(args):
    import torch_musa
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        start = perf_counter()
        emit(kind="setup", model=args.model, torch=str(torch.__version__), torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__, hardware=torch.musa.get_device_name(0),
             revision={"huginn":"bb6621b65e90b6a4b9b29ef88dc83866d450470c",
                       "ouro":"574fa66cb8bf5abdc979642d01cf2b79b16bfab1"}[args.model],
             arm="real singleton inputs, projector prices exclude packing, pages include gather")
        model, cap, ouro = huginn_rows(args,emit) if args.model == "huginn" else ouro_rows(args,emit)
        assert len(cap.attentions) == 4 and all(len(v)==4 for v in cap.projections.values())
        attention_probe(cap,ouro,emit)
        projector_probe(cap,emit)
        emit(kind="complete", elapsed_s=perf_counter()-start,
             peak_reserved_bytes=torch.musa.max_memory_reserved(), peak_allocated_bytes=torch.musa.max_memory_allocated())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("huginn","ouro"))
    for key in ("model_dir","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--panel",type=Path,default=Path("evidence/146/panel.jsonl"))
    parser.add_argument("--witnesses",type=Path,default=Path("evidence/147/witnesses.jsonl"))
    parser.add_argument("--extend-ouro-prompt",action="store_true")
    main(parser.parse_args())
