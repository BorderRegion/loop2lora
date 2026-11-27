"""Time published Ouro generation and audit shallow proposals on its actual prefixes and RNG stream."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


class Deliveries:
    def __init__(self, prefix):
        self.prefix = prefix
        self.started = False
        self.clock = []
        self.words = []

    def put(self, output):
        if not self.started:
            assert output.reshape(-1).tolist() == self.prefix
            self.started = True
            return
        assert output.numel() == 1 and output.device.type == "cpu"
        self.clock.append(perf_counter_ns())
        self.words.append(int(output))

    def end(self):
        pass


def fresh_cache(depth, layers):
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()
    cache.append_new_layers(depth * layers - 1)
    return cache


def config(model, mode, limit):
    from transformers import GenerationConfig
    options = dict(do_sample=mode == "sampling", max_new_tokens=limit, use_cache=True,
                   bos_token_id=model.config.bos_token_id, eos_token_id=model.config.eos_token_id,
                   pad_token_id=model.config.pad_token_id)
    if options["pad_token_id"] is None:
        eos = options["eos_token_id"]
        options["pad_token_id"] = eos[0] if isinstance(eos, list) else eos
    if mode == "sampling":
        options.update(temperature=0.8, top_p=0.95, top_k=0)
    return GenerationConfig(**options)


def select_requests(rows, lengths):
    selected = []
    for depth in (4, 8):
        for mode in ("greedy", "sampling"):
            pool = [r for r in rows if r["split"] == "development"
                    and r["mode"] == mode and r["ouro_depth"] == depth]
            for length in lengths:
                r = min(pool, key=lambda x: (abs(x["models"]["ouro"]["tokens"]-length), x["row"]))
                selected.append((length, r))
                pool.remove(r)
    return selected


def tensor_sha(value):
    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()


def sample_logits(logits, mode, rng_state=None):
    if mode == "greedy":
        return int(logits.argmax(-1))
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper
    scores = TemperatureLogitsWarper(0.8)(None, logits.float())
    scores = TopPLogitsWarper(0.95)(None, scores)
    if rng_state is not None:
        torch.musa.set_rng_state(rng_state)
    return int(torch.multinomial(scores.softmax(-1), 1))


def cache_audit(first, second, last_prefix_input, emitted):
    assert len(first.layers) == len(second.layers)
    changed = []
    tails = []
    for i, (left, right) in enumerate(zip(first.layers, second.layers, strict=True)):
        for kind in ("keys", "values"):
            x, y = getattr(left, kind), getattr(right, kind)
            assert x.shape == y.shape and x.size(2) == last_prefix_input + emitted
            if not torch.equal(x.view(torch.int16), y.view(torch.int16)):
                changed.append([i, kind])
            tails.append(y[0,:,last_prefix_input:].transpose(0,1).contiguous())
    by_position = torch.stack(tails, dim=1)
    return dict(effective_tensors_checked=2*len(first.layers), changed_tensors=changed,
                position_kv_sha256=[tensor_sha(row) for row in by_position])


@torch.inference_mode()
def run_case(model, row, ids, limit):
    depth = row["ouro_depth"]
    model.config.total_ut_steps = model.model.total_ut_steps = depth
    layers = len(model.model.layers)
    x = torch.tensor([ids], dtype=torch.long, device="musa")
    options = config(model, row["mode"], min(limit, row["output_budget"]))
    native = dict(input_ids=x, generation_config=options, logits_to_keep=1, exit_at_step=depth-1)
    def seed():
        torch.manual_seed(row["seed"])
        torch.musa.manual_seed(row["seed"])

    first = fresh_cache(depth, layers)
    delivered = Deliveries(ids)
    seed()
    torch.musa.synchronize()
    begin = perf_counter_ns()
    generated = model.generate(**native, past_key_values=first, streamer=delivered)
    torch.musa.synchronize()
    end = perf_counter_ns()
    words = generated[0, len(ids):].tolist()
    assert words == delivered.words and words

    states, rng = [], []
    second = fresh_cache(depth, layers)
    def capture_hidden(_, args, out):
        states.append(out[:, -1:].detach().clone())
    def capture_rng(_, args):
        rng.append(torch.musa.get_rng_state().clone())
    h = model.model.norm.register_forward_hook(capture_hidden)
    g = model.register_forward_pre_hook(capture_rng)
    try:
        seed()
        audit = model.generate(**native, past_key_values=second, return_dict_in_generate=True, output_logits=True)
    finally:
        h.remove()
        g.remove()
    replay_words = audit.sequences[0, len(ids):].tolist()
    if replay_words != words:
        common = next((i for i, (a,b) in enumerate(zip(words, replay_words)) if a != b),
                      min(len(words), len(replay_words)))
        top = audit.logits[common][0].float().topk(2) if common < len(audit.logits) else None
        return dict(depth=depth, mode=row["mode"], input_tokens=len(ids), seed=row["seed"],
                    reference_mismatch=True, first_output_index=common, clean_words=words, replay_words=replay_words,
                    replay_top_ids=top.indices.tolist() if top is not None else [],
                    replay_top_values=top.values.tolist() if top is not None else [])
    assert len(audit.logits) == len(words) == len(rng) and len(states) == depth*len(words)
    cache = cache_audit(first, second, len(ids)-1, len(words))
    if cache["changed_tensors"]:
        raise ValueError(f"native KV replay differs at {cache['changed_tensors'][:2]}")
    events = []
    for i, (actual, official) in enumerate(zip(words, audit.logits, strict=True)):
        reads = []
        for d in range(depth):
            logits = model.lm_head(states[i*depth+d])[:, -1]
            top = logits.float().topk(2).values[0].tolist()
            pick = sample_logits(logits, row["mode"], rng[i])
            reads.append(dict(depth=d+1, greedy=int(logits.argmax(-1)), proposal=pick, margin=top[0]-top[1]))
        if not torch.equal(logits, official) or reads[-1]["proposal"] != actual:
            raise ValueError(f"native logits or generation draw mismatch at request {row['row']}, output {i}")
        events.append(dict(actual=actual, native_logit_sha256=tensor_sha(official), reads=reads))
    clock = [(t-begin)/1e6 for t in delivered.clock]
    return dict(depth=depth, mode=row["mode"], seed=row["seed"], input_tokens=len(ids), limit=options.max_new_tokens,
                native_logit_dtype=str(audit.logits[0].dtype),
                native_delivery_ms=clock, ttft_ms=clock[0], itl_ms=[b-a for a,b in zip(clock,clock[1:])],
                complete_ms=(end-begin)/1e6, events=events, cache=cache)


def main(args):
    import torch_musa
    import transformers
    model, _, _ = load_ouro(args.model_dir, "musa")
    if model.config._attn_implementation != "eager" or any(
            layer.attention_type != "full_attention" for layer in model.model.layers):
        raise ValueError("configuration differs from registered full-attention reference")
    if hasattr(torch.musa, "set_per_process_memory_fraction"):
        model_limit = 42*2**30 / torch.musa.get_device_properties(0).total_memory
        torch.musa.set_per_process_memory_fraction(model_limit)
    manifest = json.loads(args.manifest.read_text())
    raw = args.tokens.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["token_cache_sha256"]
    inputs = json.loads(raw)
    selected = select_requests(manifest["requests"], args.lengths)
    with args.output.open("x", buffering=1) as out:
        def emit(**fields):
            out.write(json.dumps(fields, allow_nan=False)+"\n")
        emit(kind="setup", selected=[r["row"] for _,r in selected], device=torch.musa.get_device_name(0),
             torch=str(torch.__version__), torch_musa=str(torch_musa.__version__), transformers=transformers.__version__,
             manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(), tokens_cap=args.lookahead,
             measurement="one published generate with CPU streamer, separate seeded replay with per-depth reads and full KV audit")
        failures = []
        for length, row in selected:
            ids = inputs[str(row["row"])]["ouro"]
            assert token_sha(ids) == row["models"]["ouro"]["sha256"]
            result = run_case(model, row, ids, args.lookahead)
            failed = result.get("reference_mismatch", False)
            if failed:
                failures.append(row["row"])
            emit(kind="reference_mismatch" if failed else "request", row=row["row"], selected_length=length, **result)
        emit(kind="complete", failed_rows=failures, peak_reserved_bytes=torch.musa.max_memory_reserved())
        if failures:
            raise ValueError(f"native replay differs for Azure rows {failures}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("model_dir", "manifest", "tokens", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--lengths", nargs="+", type=int, default=[128,512])
    p.add_argument("--lookahead", type=int, default=32)
    main(p.parse_args())
