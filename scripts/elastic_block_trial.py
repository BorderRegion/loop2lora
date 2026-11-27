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


class TinyDraft:
    def __init__(self, model):
        self.model = model
        self.cache = None
        self.fed = []

    def propose(self, history, remaining, stops):
        cap = min(3, remaining - 1)
        if not cap or 3 in history or 4 in history:
            return []
        # The native correction, if any, is the last committed word. A matching
        # draft beyond that boundary cannot contribute KV to the next block.
        keep = min(len(self.fed), len(history) - 1)
        if self.fed[:keep] != history[:keep]:
            raise ValueError("draft cache has an unconfirmed ancestor")
        if len(self.fed) > keep:
            self.cache.crop(keep)
            del self.fed[keep:]
        inputs = history[keep:]
        draft = []
        for _ in range(cap):
            x = torch.tensor([inputs], dtype=torch.long, device="cpu")
            out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
            self.cache = out.past_key_values
            self.fed.extend(inputs)
            token = int(out.logits[0, -1].argmax())
            if token in stops or token in (3, 4):
                break
            draft.append(token)
            inputs = [token]
        return draft


def decode(model, source, bank, programs, cohort, prompts, arm, layout, stops, tiny, replay,
           *, bucket_factory=OuroBucket, clear_tail=poison_tail):
    # Published native words enter only the ideal proposer. Timed CDB/copy receive
    # ordinary serving inputs, the original sampling state, and the output budget.
    lanes = []
    for slot, info in cohort:
        prompt = prompts[slot]
        clear_tail(bank, slot, len(prompt))
        lanes.append(dict(slot=slot, length=len(prompt), mode=info["mode"], rng=info["rng"],
                          limit=info["limit"], history=prompt + [info["first"]],
                          serial_priority=info["serial_priority"],
                          clocks=[0], scores=[], assistant=TinyDraft(tiny) if arm == "tiny4" else None,
                          oracle=info["words"] if arm.startswith("oracle") else None))
    cold_before = sum(p.cold_ms for p in programs.values())
    blocks = []
    torch.musa.synchronize()
    start = perf_counter_ns()
    while True:
        active = []
        tokens = []
        addresses = []
        ready = [lane for lane in lanes if len(lane["history"]) - lane["length"] < lane["limit"]
                 and lane["history"][-1] not in stops]
        if arm == "serial" and ready:
            ready = [min(ready, key=lambda lane: lane["serial_priority"])]
        for lane in ready:
            history = lane["history"]
            count = len(history) - lane["length"]
            remaining = lane["limit"] - count
            draft_ns = 0
            if arm in ("tiny4", "tiny_free4"):
                address = (lane["slot"], tuple(history))
                if arm == "tiny4":
                    draft_start = perf_counter_ns()
                    proposal = lane["assistant"].propose(history, remaining, stops)
                    draft_ns = perf_counter_ns() - draft_start
                    if replay.setdefault(address, proposal) != proposal:
                        raise ValueError("CPU drafter changed on a repeated prefix")
                else:
                    proposal = replay[address]
            else:
                source_arm = arm
                if arm == "serial":
                    source_arm = "cdb"
                elif arm == "oracle24":
                    source_arm = ("oracle2", "oracle4")[lane["slot"]]
                elif arm == "oracle42":
                    source_arm = ("oracle4", "oracle2")[lane["slot"]]
                proposal = propose(source_arm, history, remaining, stops, (lane["oracle"], count))
            offset = len(tokens)
            first = len(history) - 1
            inputs = [history[-1], *proposal]
            tokens.extend(inputs)
            addresses.extend((lane["slot"], first + j) for j in range(len(inputs)))
            active.append((lane, offset, proposal, draft_ns))
        if not active:
            break
        width = len(tokens)
        key = (width, layout)
        if key not in programs:
            programs[key] = bucket_factory(model, source, bank, width, max_attention_graphs=32,
                                           attention_layout=layout)
        bucket = programs[key]
        ids = torch.tensor(tokens, device="musa", dtype=torch.long)[:, None]
        states = list(model.model.embed_tokens(ids).split(1))
        for visit in range(bank.depth):
            states = bucket.run([(slot, visit, pos, state)
                                 for (slot, pos), state in zip(addresses, states, strict=True)])
        block_lanes = []
        for lane, offset, draft, draft_ns in active:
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
            block_lanes.append(dict(slot=lane["slot"], proposed=draft, commits=committed, draft_ns=draft_ns))
        blocks.append(dict(positions=width, lanes=block_lanes))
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
        tiny = None
        if "tiny4" in args.arms:
            from transformers import AutoModelForCausalLM
            torch.set_num_threads(4)
            weights = args.tiny_dir / "model.safetensors"
            with weights.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
                if digest is None:
                    digest = hashlib.sha256(f.read()).hexdigest()
            if digest != "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c":
                raise ValueError("assistant weight file changed")
            begin = perf_counter_ns()
            tiny = AutoModelForCausalLM.from_pretrained(args.tiny_dir, torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa", local_files_only=True).cpu().eval()
            emit(kind="assistant", revision="12fd25f77366fa6b3b4b768ec3050bf629380bac", sha256=digest,
                 cpu_threads=torch.get_num_threads(), dtype=str(tiny.dtype), residency_ns=perf_counter_ns()-begin)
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
                info["serial_priority"] = (row["slo"] != "relaxed", len(prompt), row["row"])
                bank.seed(slot, info.pop("prefix"), len(prompt))
                infos.append((slot, info))
                emit(kind="reference", panel=panel, row=row["row"], mode=row["mode"], length=len(prompt),
                     seed=row["seed"], limit=info["limit"], words=info["words"], logits=info["logits"],
                     kv=info["kv"], actual_prefill_ms=info["prefill_ttft_ms"], eos=sorted(stops))
            cohorts = [infos[i:i + args.batch] for i in range(0, len(infos), args.batch)]
            programs = {}
            replay = {}
            for iteration, arms in enumerate([args.arms, list(reversed(args.arms))]):
                for arm in arms:
                    for cohort in cohorts:
                        result = decode(model, source, bank, programs, cohort, prompts, arm, args.layout, stops,
                                        tiny, replay)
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
    p.add_argument("--arms", nargs="+", choices=("cdb", "serial", "oracle2", "copy4", "oracle4",
                                                  "oracle24", "oracle42", "tiny4", "tiny_free4"),
                   default=["cdb", "oracle2", "copy4", "oracle4"])
    p.add_argument("--tiny-dir", type=Path, default=Path("scratch/210-assistant/tiny"))
    p.add_argument("--layout", choices=("causal_block", "shared_gather"), default="causal_block")
    args = p.parse_args()
    if "tiny_free4" in args.arms and ("tiny4" not in args.arms
                                      or args.arms.index("tiny4") > args.arms.index("tiny_free4")):
        p.error("record the causal tiny4 proposals before replaying them")
    main(args)
