"""Audit actual full-depth Ouro context-copy blocks against continuations of the same native prefill."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_copy_frontier import block_draft
from elastic_ouro_bucket import OuroBucket, OuroStore
from elastic_ouro_reference import select_requests, tensor_sha
from elastic_ouro_serve import draw, prepare
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


def poison_tail(bank, slot, length):
    # Keep the original prefix. Suffixes of the previous control cannot supply valid state to this arm.
    for visit in range(bank.depth):
        base = bank.base_offsets[slot * bank.depth + visit]
        for arena in (bank.keys, bank.values):
            layers = arena.view(bank.layers, bank.stage_stride, *arena.shape[1:])
            layers[:, base + length:base + bank.capacities[slot]].fill_(float("nan"))


def compare(info, index, word, scores, state, layers):
    kv_hash = tensor_sha(state)
    logits_hash = tensor_sha(scores.float())
    result = dict(output_index=index, word=word, logits_sha=logits_hash, kv_sha=kv_hash)
    if index >= len(info["words"]):
        result["error"] = "output past native EOS"
        return result
    expected_word = info["words"][index]
    expected_kv = info["kv"][index - 1]
    expected_logits = info["logits"][index - 1]
    if (word, kv_hash, logits_hash) == (expected_word, expected_kv, expected_logits):
        return result
    result.update(error="native continuation differed", native_word=expected_word,
                  native_kv_sha=expected_kv, native_logits_sha=expected_logits)
    if kv_hash != expected_kv:
        unequal = state.cpu().view(torch.int16) != info["kv_reference"][index - 1].view(torch.int16)
        tensor, head, channel = unequal.nonzero()[0].tolist()
        visit, layer = divmod(tensor // 2, layers)
        result.update(kv_changed_elements=int(unequal.sum()), first_kv=dict(
            visit=visit, layer=layer, part=("K", "V")[tensor % 2], head=head, channel=channel))
    return result


def verify_request(model, source, bank, programs, slot, info, ids, layout, stops, emit):
    history = ids + [info["first"]]
    rng = info["rng"]
    poison_tail(bank, slot, len(ids))
    block = 0
    while len(history) - len(ids) < info["limit"] and history[-1] not in stops:
        committed = len(history) - len(ids)
        draft = block_draft(history, info["limit"] - committed, 8, stops)
        inputs = [history[-1], *draft]
        width = len(inputs)
        start = len(history) - 1
        embedded = model.model.embed_tokens(torch.tensor([inputs], device="musa"))
        states = list(embedded.split(1, dim=1))
        torch.musa.synchronize()
        before = perf_counter_ns()
        if width not in programs:
            programs[width] = OuroBucket(model, source, bank, width)
        bucket = programs[width]
        for visit in range(bank.depth):
            jobs = [(slot, visit, start + j, state) for j, state in enumerate(states)]
            states = bucket.run(jobs, attention_layout=layout)
        torch.musa.synchronize()
        core_ns = perf_counter_ns() - before
        gathered = (sum(range(start + 1, start + width + 1)) if layout == "native" else start + width)
        decisions = []
        for j, state in enumerate(states):
            scores = model.lm_head(state)[:, -1]
            word, rng = draw(scores, info["mode"], rng)
            check = compare(info, committed + j, word, scores, bank.position(slot, start + j), bank.layers)
            decisions.append(check)
            if "error" in check:
                break
            history.append(word)
            if j == len(draft) or word != draft[j]:
                break
        passed = "error" not in decisions[-1]
        emit(kind="block", row=info["row"], layout=layout, block=block, start=start, inputs=inputs,
             logical_gathered_length_per_layer=gathered,
             attention_calls_per_layer=1 if layout == "causal_block" else width,
             visits=bank.depth, physical_layers=bank.layers, core_with_captures_ns=core_ns,
             decisions=decisions, matched=passed,
             discarded=width-len(decisions) if passed else None)
        if not passed:
            return False
        block += 1
    if history[len(ids):] != info["words"]:
        raise ValueError("verified blocks stopped before the native continuation")
    emit(kind="arm", layout=layout, row=info["row"], words=history[len(ids):], blocks=block)
    return True


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    payload = args.tokens.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["token_cache_sha256"]:
        raise ValueError("trace token cache changed")
    ids = json.loads(payload)
    rows = [row for _, row in select_requests(manifest["requests"], [512]) if row["ouro_depth"] == 4]
    if [r["row"] for r in rows] != [6638, 6626]:
        raise ValueError("registered development inputs changed")
    props = torch.musa.get_device_properties(0)
    torch.musa.set_per_process_memory_fraction(42*2**30 / props.total_memory)
    with args.output.open("x", buffering=1) as out:
        def emit(**record):
            out.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", model="ouro", depth=4, output_limit=16, copy_cap=8,
             manifest_sha256=hashlib.sha256(raw).hexdigest(), token_id_sha256=manifest["token_cache_sha256"],
             torch=str(torch.__version__), torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__, device=torch.musa.get_device_name(0))
        model, _, source = load_ouro(args.model_dir, "musa")
        model.config.total_ut_steps = model.model.total_ut_steps = 4
        eos = model.config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos or [])
        programs = {}
        bank = OuroStore(model, [r["models"]["ouro"]["tokens"] + 16 for r in rows], 4)
        failed = set()
        for slot, row in enumerate(rows):
            prompt = ids[str(row["row"])]["ouro"]
            if token_sha(prompt) != row["models"]["ouro"]["sha256"]:
                raise ValueError("unexpected development prompt")
            info = prepare(model, row, prompt, row["mode"], 16, retain_kv_reference=True)
            bank.seed(slot, info.pop("prefix"), len(prompt))
            emit(kind="reference", row=row["row"], mode=row["mode"], length=len(prompt), seed=row["seed"],
                 eos=sorted(stops), words=info["words"], logits=info["logits"], kv=info["kv"],
                 native_prefill_ms=info["prefill_ttft_ms"])
            for layout in ("native", "causal_block", "shared_gather"):
                if layout in failed:
                    continue
                if not verify_request(model, source, bank, programs, slot, info, prompt, layout, stops, emit):
                    failed.add(layout)
                    if layout == "native":
                        raise ValueError("native single-position reduction control failed")
        emit(kind="complete", failed_layouts=sorted(failed), peak_reserved_bytes=torch.musa.max_memory_reserved(),
             captures={w:dict(attention=b.attention_captures, evictions=b.evictions, cold_ms=b.cold_ms)
                       for w,b in programs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "manifest", "tokens", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
