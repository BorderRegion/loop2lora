"""Replay identical inputs at a raw singleton/fixed-width greedy divergence."""

import argparse
import json
from pathlib import Path
import time

import torch

from decode import ContiguousKV, run_token, starts
from early_wake import Decoder, sha
from huginn_runtime import load_model, step, sync


def singleton(model, cache, state, word, position, depth):
    cache.length = position
    cache.begin(1)
    device = state.device
    pos = torch.tensor([position], device=device)
    embed, _ = model.embed_inputs(torch.tensor([[word]], device=device), cache_position=pos, past_key_values=cache)
    freq = model.freqs_cis.index_select(1, pos)
    for d in range(1, depth + 1):
        state = step(model, state, embed, freq, d, cache)
    output = model.predict_from_latents(state, cache_position=pos, past_key_values=cache)
    return state, output


def packed(decoder, word, pos):
    tok = decoder.token(pos, word)
    for d in range(1, decoder.depth + 1):
        tok.state, = decoder.pack([(True, pos, d)], [tok.state], decoder.core_width, [tok.embed])
    with decoder.bank.route([(True, pos, decoder.depth)], coda=True):
        result = decoder.model.predict_from_latents(torch.cat([tok.state, tok.state], dim=1),
            cache_position=torch.tensor([pos, pos], device=decoder.device))
    return tok.state, result


def describe(logits, a, b):
    scores = logits[0, 0].float().cpu()
    top = torch.argsort(scores, descending=True, stable=True)[:6]
    return dict(first=int(torch.argmax(scores)), top_ids=top.tolist(), scores=scores[top].tolist(),
                winner_pair_scores=scores[[a, b]].tolist(), margin=float(scores[a] - scores[b]))


def largest_relative(x, y):
    delta = (x.float() - y.float()).flatten()
    return dict(max_abs=float(delta.abs().max()), rel_l2=float(delta.norm() / x.float().norm()))


@torch.inference_mode()
def main(args):
    rows = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("the independent panel must finish before choosing positions")
    setup = rows[0]
    prompts = {r["i"]: r for r in rows if r["kind"] == "prompt"}
    arms = {(r["i"], r["arm"]): r["words"] for r in rows if r["kind"] == "arm"}
    choices = {}
    for i, prompt in prompts.items():
        raw, fixed = arms[i, "raw"], arms[i, "serial"]
        index = next((j for j,(a,b) in enumerate(zip(raw, fixed)) if a != b), None)
        if index is not None:
            choices.setdefault(prompt["domain"], []).append((index, i))
    chosen = [(domain, *min(v)) for domain, v in choices.items()]
    depth, stride = setup["depth"], setup["stride"]
    model, _ = load_model(args.assets / "huginn", args.device)
    with args.output.open("x", buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r, allow_nan=False) + "\n")
        emit(kind="setup", source_hash=sha(args.panel), chosen=chosen, depth=depth, stride=stride,
             model_revision=setup["model_revision"], sha256=setup["sha256"], torch=str(torch.__version__))
        for domain, index, i in chosen:
            prompt, raw, fixed = prompts[i], arms[i, "raw"], arms[i, "serial"]
            p = len(prompt["ids"])
            states = starts(model, p, setup["count"], prompt["seed"])
            pos = torch.arange(p, device=args.device)
            cache = ContiguousKV(p + setup["count"])
            start = time.perf_counter()
            first = int(run_token(model, torch.tensor([prompt["ids"]], device=args.device), states[0], pos,
                                  cache, depth).argmax())
            if first != prompt["first"]:
                raise ValueError("prefill failed to reproduce")
            fixed_cache = ContiguousKV(cache.capacity)
            fixed_cache.tensors = {slot: tuple(x.clone() for x in part) for slot, part in cache.tensors.items()}
            decoder = Decoder(model, fixed_cache, None, states, p, depth, stride, "serial")
            word = first
            for j in range(index + 1):
                hs, single = singleton(model, cache, states[j + 1], word, p + j, depth)
                hp, multi = packed(decoder, word, p + j)
                if int(single.logits[0, 0].argmax()) != raw[j] or int(multi.logits[0, 0].argmax()) != fixed[j]:
                    raise AssertionError(f"source trajectory not reproduced at {i=} {j=}")
                if j < index:
                    word = raw[j]
            a, b = raw[index], fixed[index]
            pos = torch.tensor([p + index], device=args.device)
            logits = dict(single=single.logits, packed=multi.logits,
                single_head_on_packed=model.lm_head(multi.latent_states[:, :1].contiguous()).float(),
                packed_head_on_single=model.lm_head(single.latent_states.repeat(1, 2, 1)).float())
            for name, state, history in [
                ("single_coda_packed_hidden_packed_history", hp, fixed_cache),
                ("single_coda_packed_hidden_single_history", hp, cache),
                ("single_coda_single_hidden_packed_history", hs, fixed_cache)]:
                logits[name] = model.predict_from_latents(state, cache_position=pos, past_key_values=history).logits
            _, rerun = singleton(model, fixed_cache, states[index + 1], word, p + index, depth)
            logits["single_current_on_packed_history"] = rerun.logits
            _, native_check = singleton(model, cache, states[index + 1], word, p + index, depth)
            logits["single_current_on_single_history"] = native_check.logits
            if not torch.equal(single.logits, native_check.logits):
                raise AssertionError("raw counterfactual replay was not exact")
            sync(args.device)
            emit(kind="witness", i=i, domain=domain, index=index + 1, position=p + index,
                 prompt=prompt.get("article", prompt.get("prompt")), input_word=word,
                 raw_winner=a, fixed_winner=b, elapsed_s=time.perf_counter() - start,
                 core_error=largest_relative(hs, hp),
                 coda_error=largest_relative(single.latent_states, multi.latent_states[:, :1]),
                 choices={k: describe(scores, a, b) for k, scores in logits.items()})
            print(f"doc {i}, output {index + 1} reproduced", flush=True)
            del decoder, fixed_cache, cache
        emit(kind="complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="musa")
    main(p.parse_args())
