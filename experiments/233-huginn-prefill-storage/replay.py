"""Exercise the pinned Huginn attention and cache on a small, full-depth CPU model."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from elastic_huginn_cache import full_cache

SOURCES = {
    "raven_modeling_minimal.py": "a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa",
    "raven_config_minimal.py": "36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278",
    "config.json": "e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c",
}


def feed(hasher, tensor):
    hasher.update(str((list(tensor.shape), str(tensor.dtype))).encode())
    hasher.update(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())


def make_cache(source, arm, layers, capacity, config):
    if arm != "static":
        return full_cache(source, "prefill-owned" if arm == "prefill-owned" else "native"), None
    args = (capacity, layers, config.n_heads, config.head_dim)
    try:
        return source.HuginnStaticCache(*args, dtype=torch.bfloat16), None
    except ValueError as exc:
        # Transformers 4.57 requires the base Cache to name its own layers.
        # The checkpoint allocates and manages all tensors in the subclass.
        if "layers" not in str(exc):
            raise
        init = source.Cache.__init__
        with patch.object(source.Cache, "__init__", lambda self: init(self, layers=[])):
            return source.HuginnStaticCache(*args, dtype=torch.bfloat16), str(exc)


def snapshot(bank, layer_ids, static):
    seen = bank.get_seq_length()
    storage = {}
    digest = hashlib.sha256()

    def own(tensor):
        backing = tensor.untyped_storage()
        storage[backing.data_ptr()] = backing.nbytes()

    for collection in (bank.key_cache, bank.value_cache):
        if static:
            own(collection)
        else:
            assert set(collection) == (set(layer_ids) if seen else set())
        for layer in layer_ids:
            if static:
                assert bank.valid_mask[layer, :seen].all() and not bank.valid_mask[layer, seen:].any()
                history = collection[layer, :, :, :seen]
            elif seen:
                slots = collection[layer]
                assert list(slots) == list(range(seen))
                for slot in slots.values():
                    own(slot)
                history = torch.stack(list(slots.values()), dim=-2)
            if seen:
                feed(digest, history)
    if static:
        own(bank.valid_mask)
    return dict(length=seen, kv=digest.hexdigest(), backing_bytes=sum(storage.values()))


def exercise(source, model, arm):
    clients = [(5, 16), (11, 32)]
    banks, layer_ids, traces, last_word, buffers = [], [], {}, {}, {}
    static = arm == "static"
    compatibility = None
    for client, (length, depth) in enumerate(clients):
        ids = list(range(2 + 4 * depth)) + [-1, -2]
        layer_ids.append(ids)
        bank, compatibility = make_cache(source, arm, len(ids), length + 3, model.config)
        banks.append(bank)
        update = bank.update

        def observed(keys, values, step, *args, original=update, owner=bank):
            if arm == "clone":
                buffers["extra_copy_bytes"] += (keys.numel() + values.numel()) * keys.element_size()
                keys = keys.clone(memory_format=torch.contiguous_format)
                values = values.clone(memory_format=torch.contiguous_format)
            result = original(keys, values, step, *args)
            if arm == "prefill-owned" and keys.size(-2) > 1:
                for collection, readout in zip((owner.key_cache, owner.value_cache), result):
                    backing = readout.untyped_storage().data_ptr()
                    assert all(slot.untyped_storage().data_ptr() == backing for slot in collection[int(step)].values())
            for tensor in result:
                feed(buffers["readout"], tensor)
                buffers["stride"].update(str(tensor.stride()).encode())
            buffers["updates"] += 1
            return result

        bank.update = observed

    def attention_hook(module, inputs, output):
        feed(buffers["attention"], output)

    hooks = [m.register_forward_hook(attention_hook) for m in model.modules()
             if isinstance(m, source.CausalSelfAttention)]
    for phase in ("prefill", "decode", "rollback", "replace", "reset"):
        for client, (length, depth) in enumerate(clients):
            bank = banks[client]
            if phase in ("rollback", "replace") and static:
                continue  # published static class has no rollback operation
            if phase == "reset":
                bank.reset()
                record = snapshot(bank, layer_ids[client], static)
            elif phase == "rollback":
                bank.clear_last_k_entries(1)
                record = snapshot(bank, layer_ids[client], static)
                assert record == traces[f"{client}/prefill"]["cache"]
            else:
                buffers = {k: hashlib.sha256() for k in ("readout", "stride", "attention")}
                buffers.update(updates=0, extra_copy_bytes=0)
                start = bank.get_seq_length()
                if phase == "prefill":
                    ids = torch.arange(length)[None] + 7 + client
                else:
                    ids = torch.tensor([[last_word[client] if phase == "decode" else 109]])
                torch.manual_seed(20261128 + 100 * client + start)
                out = model(input_ids=ids, num_steps=depth, use_cache=True, past_key_values=bank,
                            cache_position=torch.arange(start, start + ids.shape[1]))
                assert out.past_key_values is bank and torch.isfinite(out.logits).all()
                digest = hashlib.sha256()
                feed(digest, out.logits)
                feed(digest, out.latent_states)
                scores = out.logits[0, -1]
                last_word[client] = int(scores.argmax() if client == 0 else torch.multinomial(scores.softmax(-1), 1)[0])
                record = snapshot(bank, layer_ids[client], static)
                assert buffers["updates"] == len(layer_ids[client])
                traces[f"{client}/{phase}"] = dict(
                    cache=record, logits_and_latents=digest.hexdigest(), output=last_word[client],
                    rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    **{k: v.hexdigest() if hasattr(v, "hexdigest") else v for k, v in buffers.items()})
                continue
            traces[f"{client}/{phase}"] = {"cache": record}
    for hook in hooks:
        hook.remove()
    return traces, compatibility


def check(candidate, native, arm):
    checks = {}
    for event, result in candidate.items():
        target = native[event]
        keys = [k for k in target if k not in ("cache", "extra_copy_bytes")]
        equal = {k: result[k] == target[k] for k in keys}
        equal["active_kv"] = all(result["cache"][k] == target["cache"][k] for k in ("length", "kv"))
        checks[event] = equal
        if arm != "static":
            assert all(equal.values()), (arm, event, equal)
    return checks


def hf_generate(model, source):
    panels = []
    for depth, sampling in ((16, False), (32, True)):
        baseline = None
        for storage in ("native", "prefill-owned"):
            bank = full_cache(source, storage)
            torch.manual_seed(233 + depth)
            result = model.generate(
                input_ids=torch.tensor([[43, 6, 19, 53, 27]]), past_key_values=bank, num_steps=depth,
                do_sample=sampling, max_new_tokens=3, use_cache=True, pad_token_id=0,
                return_dict_in_generate=True, output_scores=True)
            assert result.past_key_values is bank and bank.get_seq_length() == 7
            scores = hashlib.sha256()
            for step in result.scores:
                feed(scores, step)
            panel = dict(depth=depth, sampling=sampling, words=result.sequences[0, 5:].tolist(),
                         scores=scores.hexdigest(), rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
            if baseline is None:
                baseline = panel
            else:
                assert panel == baseline
        panels.append(baseline)
    return panels


def real_cases(cfg):
    evidence = ROOT / "evidence/207"
    rows = {r["row"]: r for r in json.loads((evidence / "trace-prompts.json").read_bytes())["requests"]}
    cases = []
    for line in (evidence / "huginn-slo-recovery.jsonl").read_text().splitlines():
        failure = json.loads(line)
        if failure["kind"] != "failure":
            continue
        row = rows[failure["row"]]
        length = row["models"]["huginn"]["tokens"]
        layers = cfg["n_layers_in_prelude"] + cfg["n_layers_in_recurrent_block"] * failure["depth"] + cfg["n_layers_in_coda"]
        unit = 2 * length * cfg["n_embd"] * layers
        text = failure["error"]
        def field(pattern):
            return float(re.search(pattern, text).group(1))
        cases.append(dict(row=row["row"], depth=failure["depth"], length=length, layers=layers,
                          attempted_mib=field(r"allocate ([\d.]+) MiB"),
                          allocated_gib=field(r"([\d.]+) GiB is allocated"),
                          reserved_unused_gib=field(r"([\d.]+) GiB is reserved"),
                          native_full_prompt_backing_bytes=5*unit, owned_full_prompt_backing_bytes=2*unit,
                          difference_if_all_layers_complete_bytes=3*unit))
    return cases


@torch.inference_mode()
def main(args):
    folder = args.source_dir.resolve()
    for name, digest in SOURCES.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    sys.path.insert(0, str(folder.parent))
    source = importlib.import_module(f"{folder.name}.raven_modeling_minimal")
    torch.set_num_threads(1)
    torch.manual_seed(233)
    config = source.RavenConfig(n_embd=32, n_heads=4, intermediate_size=96, block_size=32,
                                vocab_size=128, padding_multiple=64)
    model = source.RavenForCausalLM(config).to(torch.bfloat16).eval()
    output = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                  random_model_seed=233, width=32, bf16=True, source_sha256=SOURCES, arms={})
    native, _ = exercise(source, model, "native")
    output["arms"]["native"] = native
    for arm in ("prefill-owned", "clone", "static"):
        events, compat = exercise(source, model, arm)
        comparisons = check(events, native, arm)
        for client, (length, layers) in enumerate(((5, 68), (11, 132))):
            event = f"{client}/prefill"
            unit = layers * length * config.n_embd * 2
            assert native[event]["cache"]["backing_bytes"] == 5 * unit
            if arm != "static":
                assert events[event]["cache"]["backing_bytes"] == 2 * unit
                assert events[f"{client}/decode"]["cache"]["backing_bytes"] == 2 * unit + (
                    5 if arm == "prefill-owned" else 2) * layers * config.n_embd * 2
        output["arms"][arm] = dict(events=events, matches_native=comparisons, base_init_compatibility=compat)
    output["original_device_failures"] = real_cases(json.loads((folder / "config.json").read_bytes()))
    output["huggingface_generate"] = hf_generate(model, source)
    with args.output.open("x") as handle:
        json.dump(output, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-dir", required=True, type=Path)
    cli.add_argument("output", type=Path)
    main(cli.parse_args())
