"""Time complete Ouro block verification with native continuations and a causal copy control."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_copy_frontier import block_draft
from elastic_copy_verify import compare, poison_tail
from elastic_ouro_bucket import OuroBucket, OuroStore
from elastic_ouro_serve import draw, prepare
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


def select_panel(manifest, panel):
    if panel == "dev":
        by_id = {r["row"]: r for r in manifest["requests"]}
        selected = [by_id[6638], by_id[6626]]
        if not all(r["split"] == "development" and r["ouro_depth"] == 4 for r in selected):
            raise ValueError("development inputs changed")
        return selected
    window = int(panel[-1])
    rows = [r for r in manifest["requests"] if r["quarter"] == window and r["split"] == "holdout"
            and r["ouro_depth"] == 4 and r["output_budget"] >= 24]
    return [min((r for r in rows if r["mode"] == mode),
                key=lambda r: (abs(r["models"]["ouro"]["tokens"] - 512), r["row"]))
            for mode in ("greedy", "sampling")]


def propose(arm, history, remaining, stops, oracle):
    if arm == "cdb":
        return []
    if arm == "copy4":
        return block_draft(history, remaining, 3, stops)
    width = {"oracle2": 2, "oracle4": 4}[arm]
    ref, offset = oracle
    draft = ref[offset:offset + min(remaining - 1, width - 1)]
    for i, token in enumerate(draft):
        if token in stops:
            return draft[:i]
    return draft


def decode(model, source, bank, programs, cohort, prompts, arm, layout, stops):
    # Published native words enter only the ideal proposer. Timed CDB/copy receive
    # ordinary serving inputs, the original sampling state, and the output budget.
    lanes = []
    for slot, info in cohort:
        prompt = prompts[slot]
        poison_tail(bank, slot, len(prompt))
        lanes.append(dict(slot=slot, length=len(prompt), mode=info["mode"], rng=info["rng"],
                          limit=info["limit"], history=prompt + [info["first"]],
                          clocks=[0], scores=[], oracle=info["words"] if arm.startswith("oracle") else None))
    cold_before = sum(p.cold_ms for p in programs.values())
    blocks = []
    torch.musa.synchronize()
    start = perf_counter_ns()
    while True:
        active = []
        tokens = []
        addresses = []
        for lane in lanes:
            history = lane["history"]
            count = len(history) - lane["length"]
            remaining = lane["limit"] - count
            if not remaining or history[-1] in stops:
                continue
            proposal = propose(arm, history, remaining, stops, (lane["oracle"], count))
            offset = len(tokens)
            first = len(history) - 1
            inputs = [history[-1], *proposal]
            tokens.extend(inputs)
            addresses.extend((lane["slot"], first + j) for j in range(len(inputs)))
            active.append((lane, offset, proposal))
        if not active:
            break
        width = len(tokens)
        key = (width, layout)
        if key not in programs:
            programs[key] = OuroBucket(model, source, bank, width, max_attention_graphs=32,
                                       attention_layout=layout)
        bucket = programs[key]
        ids = torch.tensor(tokens, device="musa", dtype=torch.long)[:, None]
        states = list(model.model.embed_tokens(ids).split(1))
        for visit in range(bank.depth):
            states = bucket.run([(slot, visit, pos, state)
                                 for (slot, pos), state in zip(addresses, states, strict=True)])
        stop_time = []
        for lane, offset, draft in active:
            committed = 0
            for j in range(len(draft) + 1):
                scores = model.lm_head(states[offset + j])[:, -1]
                token, lane["rng"] = draw(scores, lane["mode"], lane["rng"])
                clock = perf_counter_ns() - start
                lane["history"].append(token)
                lane["clocks"].append(clock)
                lane["scores"].append(scores)
                committed += 1
                if token in stops or j == len(draft) or token != draft[j]:
                    break
            stop_time.append(dict(slot=lane["slot"], proposed=draft, commits=committed))
        blocks.append(dict(positions=width, lanes=stop_time))
    torch.musa.synchronize()
    elapsed = perf_counter_ns() - start
    summaries, failures = [], []
    for lane, (slot, info) in zip(lanes, cohort, strict=True):
        words = lane["history"][lane["length"]:]
        for j, (word, scores) in enumerate(zip(words[1:], lane["scores"], strict=True)):
            check = compare(info, j + 1, word, scores, bank.position(slot, lane["length"] + j), bank.layers)
            if "error" in check:
                failures.append(dict(row=info["row"], **check))
                break
        if words != info["words"] and not any(f["row"] == info["row"] for f in failures):
            failures.append(dict(row=info["row"], error="native stop or words changed"))
        summaries.append(dict(row=info["row"], words=words, delivery_ns=lane["clocks"]))
    return dict(elapsed_ns=elapsed, capture_ms=sum(p.cold_ms for p in programs.values()) - cold_before,
                blocks=blocks, lanes=summaries, failures=failures)


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    payload = args.tokens.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["token_cache_sha256"]:
        raise ValueError("token source changed")
    token_map = json.loads(payload)
    props = torch.musa.get_device_properties(0)
    torch.musa.set_per_process_memory_fraction(42 * 2**30 / props.total_memory)
    with args.output.open("x", buffering=1) as stream:
        def emit(**record):
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")

        emit(kind="setup", panels=args.panels, batch=args.batch, arms=args.arms, layout=args.layout,
             model_revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", depth=4,
             torch=str(torch.__version__), torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__, device=torch.musa.get_device_name(0),
             manifest_sha256=hashlib.sha256(raw).hexdigest(), token_cache_sha256=manifest["token_cache_sha256"])
        model, _, source = load_ouro(args.model_dir, "musa")
        model.config.total_ut_steps = model.model.total_ut_steps = 4
        eos = model.config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos or [])
        for panel in args.panels:
            rows = select_panel(manifest, panel)
            prompts = [token_map[str(r["row"])]["ouro"] for r in rows]
            limit = 16 if panel == "dev" else 24
            bank = OuroStore(model, [len(p) + limit for p in prompts], 4)
            infos = []
            for slot, (row, prompt) in enumerate(zip(rows, prompts, strict=True)):
                if token_sha(prompt) != row["models"]["ouro"]["sha256"]:
                    raise ValueError("input changed")
                info = prepare(model, row, prompt, row["mode"], limit, retain_kv_reference=True)
                bank.seed(slot, info.pop("prefix"), len(prompt))
                infos.append((slot, info))
                emit(kind="reference", panel=panel, row=row["row"], mode=row["mode"], length=len(prompt),
                     seed=row["seed"], limit=info["limit"], words=info["words"], logits=info["logits"],
                     kv=info["kv"], actual_prefill_ms=info["prefill_ttft_ms"], eos=sorted(stops))
            cohorts = [infos[i:i + args.batch] for i in range(0, len(infos), args.batch)]
            programs = {}
            for iteration, arms in enumerate([args.arms, list(reversed(args.arms))]):
                for arm in arms:
                    for cohort in cohorts:
                        result = decode(model, source, bank, programs, cohort, prompts, arm, args.layout, stops)
                        emit(kind="arm", panel=panel, arm=arm, order=iteration, **result)
                        if result["failures"]:
                            raise ValueError("native continuation differed")
            programs.clear()
        emit(kind="complete", peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model_dir", "manifest", "tokens", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--batch", type=int, required=True, choices=(1, 2))
    p.add_argument("--panels", nargs="+", choices=("dev", "hold2", "hold3"), default=["dev"])
    p.add_argument("--arms", nargs="+", choices=("cdb", "oracle2", "copy4", "oracle4"),
                   default=["cdb", "oracle2", "copy4", "oracle4"])
    p.add_argument("--layout", choices=("causal_block", "shared_gather"), default="causal_block")
    main(p.parse_args())
