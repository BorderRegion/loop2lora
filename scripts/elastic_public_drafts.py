"""Collect the released Floodgates drafter's proposals on archived, independently verified native continuations."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import torch


MANIFEST = Path("evidence/207/trace-prompts.json")
TOKENS = Path("scratch/207-inputs/request-token-ids.json")
REFERENCES = [Path("evidence/217") / (s + ".jsonl") for s in ("long", "snapshot", "frontier", "eight")]
AUTHOR_CODE = "351b77a66f18b7e0bd1eee1c651e49345e34fe04"
AUTHOR_WEIGHTS = "da3c33bd03573f846e53186e7c37e9ef6c438229"
EXPECTED = {"ouro_min.py": "5fb3b11b3d2aee68d9cd16d8d61a4167e172f43972db1cf89497c48bea42806c",
            "drafter.py": "95cfc98b94123f7386d4a000391ba4807e459bf4191ff36fdbaf67dbcda556e1",
            "args.json": "fbb69b308c92802f24f619a68d1bbd6d5f49e19cd4d5100b8de3c801aefa214a",
            "drafter.pt": "09ad7071f8fb6dd0c133c92967159730df2773e9c3e653de7b50241f2fb1533a"}
BASE_SHA = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
SNAPSHOT = Path("scratch/216/open.pt")
SNAPSHOT_SHA = "72787811fffbc86371e2df92c29f29ac3b0ef7c460458e2973f7893e0f0e325e"
ANCHORS = 8


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while buffer := stream.read(4 << 20):
            result.update(buffer)
    return result.hexdigest()


def checked_module(directory, name):
    spec = importlib.util.spec_from_file_location(name, directory / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draft_batch(drafter, cache, cuts, roots):
    # Identical shape for every anchor. Other anchors and the context at or after the cut are masked.
    count = len(cuts)
    width = drafter.k + 1
    cuts = torch.tensor(cuts)
    tokens = torch.zeros((1, count, width), dtype=torch.long)
    tokens[0, :, 0] = torch.tensor(roots)
    flags = torch.zeros_like(tokens, dtype=torch.bool)
    flags[:, :, 0] = True
    tokens, flags = tokens.flatten(1), flags.flatten(1)
    inputs = drafter.slot_inputs(None, tokens, flags, flags.float(), None)
    positions = (cuts[:, None] + torch.arange(width)).reshape(1, -1)
    mask = drafter.masks(cuts[None, :], cache[0][0].shape[2], count, width, "cpu")
    logits, _ = drafter.round(inputs, positions, cache, mask)
    logits = logits.reshape(count, width, -1)[:, 1:, :]
    scores, ids = logits.softmax(-1).max(-1)
    return ids, scores


def load_drafter(args):
    assert all(digest(args.author / f) == s for f, s in EXPECTED.items())
    assert digest(args.model / "model.safetensors") == BASE_SHA
    cfg = json.loads((args.author / "args.json").read_bytes())
    assert (cfg["k"], cfg["rank"], cfg["rounds_max"], cfg["no_state"], cfg["no_noise"],
            cfg["feedback"], cfg["shift"], cfg["markov_rank"]) == (12, 64, 1, True, True, False, False, 0)
    ouro = checked_module(args.author, "ouro_min").OuroMin(str(args.model), device="cpu")
    dr = checked_module(args.author, "drafter").LoopFlowDrafter(ouro, k=cfg["k"], rank=cfg["rank"],
                                                               use_noise=False, use_state=False)
    weights = torch.load(args.author / "drafter.pt", weights_only=True, mmap=True, map_location="cpu")
    missing, extra = dr.load_state_dict(weights, strict=False)
    assert not extra and all(name.startswith("ouro.") for name in missing)
    assert all(p.device.type == "cpu" for p in dr.parameters())
    return dr.eval().requires_grad_(False)


def collect(dr, row, prompt, ref, snapshot, emit, context_model=None):
    words = ref["words"]
    rid = row["row"]
    assert ref["complete"] and 1 < len(words) <= row["output_budget"]
    dr.ouro.R = row["ouro_depth"]
    assert dr.ouro.R == ref["depth"]
    target = dr.ouro if context_model is None else context_model
    target.R = dr.ouro.R
    # The padded length is known on arrival, including for an early native EOS.
    public_length = len(prompt) + row["output_budget"] - 1
    ids = torch.zeros((1, public_length), dtype=torch.long)
    visible = prompt + words[:-1]
    ids[0, :len(visible)] = torch.tensor(visible)
    start = perf_counter_ns()
    _, cache = target.forward_context(ids, logits=False)
    context_ns = perf_counter_ns() - start
    emit(kind="context", row=rid, depth=dr.ouro.R, prompt=len(prompt), words=len(words),
         public_length=public_length, mode=row["mode"], seed=row["seed"], context_ns=context_ns)
    if snapshot is not None:
        assert words == snapshot["words"] and len(snapshot["prefix"]) == dr.ouro.R * dr.ouro.L
        prefix = snapshot["prefix"][-dr.ouro.L:]
        assert all(k.shape[2] == len(prompt) and v.shape == k.shape for k, v in prefix)
        cuts, roots = [len(prompt)] * ANCHORS, [words[0]] * ANCHORS
        of_paid, _ = draft_batch(dr, prefix, cuts, roots)
        builtin = dr.draft(prefix, cuts[0], roots[0], n_rounds=1)
        of_cpu, _ = draft_batch(dr, cache, cuts, roots)
        emit(kind="native_prefix_control", row=rid, paid_snapshot=of_paid[0].tolist(),
             paid_author_single=builtin, cpu_context=of_cpu[0].tolist())
    if rid in (14119, 14123):
        anchor = (len(words) - 2) // 2
        cut = len(prompt) + anchor
        changed = ids.clone()
        changed[:, cut:] = (changed[:, cut:] + 1) % dr.V
        _, other = target.forward_context(changed, logits=False)
        assert all(torch.equal(a[:, :, :cut], b[:, :, :cut])
                   for first, second in zip(cache, other, strict=True) for a, b in zip(first, second, strict=True))
        cuts = [cut] * ANCHORS
        roots = [words[anchor]] * ANCHORS
        before = draft_batch(dr, cache, cuts, roots)
        after = draft_batch(dr, other, cuts, [roots[0]] + [(w + 1) % dr.V for w in roots[1:]])
        assert all(torch.equal(a[0], b[0]) for a, b in zip(before, after, strict=True))
        emit(kind="future_control", row=rid, anchor=anchor, altered_positions=public_length-cut,
             equal_prefix_kv_tensors=2 * len(cache), equal_ids_and_confidences=True)
        del other
    for first in range(0, len(words) - 1, ANCHORS):
        anchors = list(range(first, min(first + ANCHORS, len(words) - 1)))
        active = len(anchors)
        anchors.extend([anchors[-1]] * (ANCHORS - active))
        start = perf_counter_ns()
        pred, score = draft_batch(dr, cache, [len(prompt) + a for a in anchors], [words[a] for a in anchors])
        elapsed = perf_counter_ns() - start
        emit(kind="proposals", row=rid, first=first, ids=pred[:active].tolist(),
             probabilities=score[:active].tolist(), cpu_batch_ns=elapsed)
    emit(kind="row_complete", row=rid, anchors=len(words) - 1)


def main(args):
    if any(os.environ.get(k) != "" for k in ("MUSA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
        raise ValueError("CPU collection requires both accelerator visibility variables to be empty")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(219)
    manifest = json.loads(MANIFEST.read_bytes())
    assert digest(TOKENS) == manifest["token_cache_sha256"] and digest(SNAPSHOT) == SNAPSHOT_SHA
    token_ids = json.loads(TOKENS.read_bytes())
    refs = {r["row"]: r for path in REFERENCES for r in map(json.loads, path.read_bytes().splitlines())
            if r["kind"] == "native"}
    pack = torch.load(SNAPSHOT, mmap=True, weights_only=True, map_location="cpu")
    assert pack["manifest"] == digest(MANIFEST)
    snapshots = {s["row"]: s for s in pack["states"]}
    rows = {r["row"]: r for r in manifest["requests"]}
    with args.output.open("x", buffering=1) as stream, torch.inference_mode():
        def emit(**record):
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        emit(kind="setup", torch=str(torch.__version__), host=platform.machine(), threads=torch.get_num_threads(),
             native_revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", base_sha=BASE_SHA,
             author_code=AUTHOR_CODE, author_weights=AUTHOR_WEIGHTS, author_files=EXPECTED,
             snapshot_sha=SNAPSHOT_SHA, sources={str(p): digest(p) for p in [MANIFEST, TOKENS, *REFERENCES]},
             command=sys.argv, rows=args.rows, anchors_per_batch=ANCHORS)
        dr = load_drafter(args)
        for rid in args.rows:
            collect(dr, rows[rid], token_ids[str(rid)]["ouro"], refs[rid], snapshots.get(rid), emit)
        emit(kind="complete", rows=args.rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("author", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("rows", nargs="+", type=int)
    main(parser.parse_args())
