"""Factorial interventions on the four physical blocks of Huginn's fifth pass."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from torch.nn import functional as F

from candidate_margins import documents
from causal_control import REV
from fifth_loop_evidence import Trace
from gate_curvature import ordered_candidates
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from query_direction import rotated_query
from return_head import coda


def captured_step(model, h, e, freq, depth):
    trace = Trace(model)
    with ExitStack() as stack:
        trace.capture(stack)
        updated = step(model, h, e, freq, depth)
    return updated, trace


def replay(block, x, attn_value, ffn_value):
    r = block.norm_2(x + attn_value)
    return block.norm_4(r + ffn_value)


def refresh(block, x, kv, freq):
    q = rotated_query(block.attn, block.norm_1(x), freq)
    response = F.scaled_dot_product_attention(q, *kv, is_causal=True, dropout_p=0.)
    output = block.attn.proj(response.transpose(1, 2).reshape_as(x).contiguous())
    r = block.norm_2(x + output)
    return block.norm_4(r + block.mlp(block.norm_3(r)))


def factorial(blocks, injected, trace, freq):
    states = {0: injected}
    for i, block in enumerate(blocks):
        next_states = {}
        for flags, h in states.items():
            next_states[flags] = replay(block, h, trace.attention[i], trace.ffn[i])
            next_states[flags | (1 << i)] = refresh(block, h, trace.kv[i], freq)
        states = next_states
    return states


def past_singles(blocks, injected, third, fourth):
    states = []
    for active in range(len(blocks)):
        x = injected
        for i, block in enumerate(blocks):
            a, f = fourth.attention[i], fourth.ffn[i]
            if i == active:
                a = (2*a.float() - third.attention[i].float()).to(x.dtype)
                f = (2*f.float() - third.ffn[i].float()).to(x.dtype)
            x = replay(block, x, a, f)
        states.append(x)
    return states


def relative_motion(third, fourth):
    values = []
    for i in range(4):
        score = 0.
        for prev, now in ((third.attention[i], fourth.attention[i]), (third.ffn[i], fourth.ffn[i])):
            score += (now.float()-prev.float()).square().sum(-1) / now.float().square().sum(-1).clamp_min(1e-20)
        values.append(score[0])
    return torch.stack(values, dim=-1)


def choose(singles, routes):
    positions = torch.arange(len(routes), device=routes.device)
    return torch.stack(singles)[:, 0][routes, positions][None]


def route_check(blocks, injected, trace, freq, route, expected):
    h = injected
    for i, block in enumerate(blocks):
        old = replay(block, h, trace.attention[i], trace.ffn[i])
        new = refresh(block, h, trace.kv[i], freq)
        h = torch.where((route == i)[None, :, None], new, old)
    if not torch.equal(h, expected):
        raise ValueError("mixed sequential path differs from independently combined hidden states")


def costs(model):
    block = model.transformer.core_block[0]
    weights = lambda mod: mod.weight.numel() * mod.weight.element_size()
    return dict(input_injection=weights(model.transformer.adapter),
                query=weights(block.attn.Wqkv)*block.attn.chunks[0]//sum(block.attn.chunks),
                attention_out=weights(block.attn.proj), ffn_up=weights(block.mlp.fc), ffn_down=weights(block.mlp.proj),
                hidden=model.config.n_embd, full_ffn=block.mlp.proj.weight.shape[1])


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(6)
    raw = read(args.reference)
    setup = raw[0]
    if (raw[-1]["kind"] != "complete" or setup["revision"] != REV or
            digest(args.assets / "test.parquet") != setup["wiki_test_sha256"] or digest(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("reference panel differs")
    docs = {(r["corpus"], r["i"]): r for r in raw if r["kind"] == "document"}
    refarms = {(r["corpus"], r["i"], r["arm"]): r for r in raw if r["kind"] == "arm"}
    model, tok = load_model(args.assets / "huginn", args.device)
    blocks = model.transformer.core_block
    if len(blocks) != 4 or model.config.test_time_noise:
        raise ValueError("this cut requires the four deterministic physical blocks")
    n = 0
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=setup["wiki_revision"], wiki_test_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"], reference_sha256=digest(args.reference), matrix_bytes=costs(model),
             torch=str(torch.__version__), transformers=transformers.__version__, device=torch.musa.get_device_name())
        for corpus, i, meta, cpu in documents(args, tok):
            doc = docs[corpus, i]
            token_hash = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if token_hash != doc["token_sha256"] or meta != doc["meta"] or cpu[1:].tolist() != doc["labels"]:
                raise ValueError("document identity differs")
            def event(**r):
                emit(corpus=corpus, i=i, **r)
            labels = cpu[1:].to(args.device)
            pos = torch.arange(len(labels), device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(cpu[None, :-1].to(args.device), position_ids=pos)
            h = initial(model, e, doc["seed"])
            for depth in (1, 2):
                h = step(model, h, e, freq, depth)
            h, third = captured_step(model, h, e, freq, 3)
            h4, fourth = captured_step(model, h, e, freq, 4)
            natives = {4: coda(model, h4, freq)[0]}
            h = h4
            for depth in range(5, 9):
                h = step(model, h, e, freq, depth)
                if depth != 7:
                    natives[depth] = coda(model, h, freq)[0]
            pair = ordered_candidates(natives[4])[1][:, :2]
            teacher = natives[8].log_softmax(-1)
            prob = teacher.exp()
            event(kind="document", token_sha256=token_hash, seed=doc["seed"], labels=labels.tolist(), pair=pair.tolist())
            def evaluate(label, logits):
                lp = logits.log_softmax(-1)
                kl = (prob * (teacher - lp)).sum(-1)
                margin = logits.gather(1, pair)
                chosen = logits.argmax(-1).tolist()
                if label.startswith("native"):
                    old = refarms[corpus, i, "bf" + label[6:]]
                    if chosen != old["chosen"] or abs(float(kl.mean()) - old["kl"]) > 1e-5:
                        raise ValueError(f"native values differ at {corpus} {i} {label}")
                event(kind="arm", arm=label, kl=kl.tolist(), nll=(-lp.gather(1, labels[:, None])[:, 0]).tolist(),
                      margin=(margin[:, 0]-margin[:, 1]).tolist(), chosen=chosen)
                return kl
            for depth, logits in natives.items():
                evaluate(f"native{depth}", logits)
            injected = model.transformer.adapter(torch.cat((h4, e), dim=-1))
            vertices = factorial(blocks, injected, fourth, freq)
            for flags, attn, ff in ((0, "replay", "replay"), (15, "oldkv", "current")):
                with ExitStack() as stack:
                    fourth.intervene(stack, attn, ff)
                    control = step(model, h4, e, freq, 5)
                if not torch.equal(vertices[flags], control):
                    raise ValueError(f"independent unrolled endpoint differs at mask {flags}")
            single_kl = {}
            for flags in range(16):
                kl = evaluate(f"mask{flags}", coda(model, vertices[flags], freq)[0])
                if flags in (1, 2, 4, 8):
                    single_kl[flags] = kl
            scores = relative_motion(third, fourth)
            singles = [vertices[1 << j] for j in range(4)]
            histories = past_singles(blocks, injected, third, fourth)
            for j, hidden in enumerate(histories):
                evaluate(f"past{j}", coda(model, hidden, freq)[0])
            selected = scores.argmax(-1)
            target_route = torch.stack([single_kl[1 << j] for j in range(4)], dim=-1).argmin(-1)
            selected_hidden = choose(singles, selected)
            route_check(blocks, injected, fourth, freq, selected, selected_hidden)
            for name, value in (("motion", selected_hidden), ("past_motion", choose(histories, selected)),
                                ("cycle", choose(singles, pos % 4)), ("target_route", choose(singles, target_route))):
                evaluate(name, coda(model, value, freq)[0])
            event(kind="routes", input_scores=scores.tolist(), motion=selected.tolist(), target_route=target_route.tolist(),
                  same_mask_endpoints=True, mixed_hidden_bitwise=True)
            n += len(pos)
        sync(args.device)
        if n != 3584 or out.tell() > 10 * 2**20:
            raise ValueError("panel size or evidence space exceeded")
        emit(kind="complete", positions=n, seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "books", "reference", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="musa")
    run(p.parse_args())
