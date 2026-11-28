"""Read the E225 deadline prefixes with the same CPU merged mask drafter as E220."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from elastic_merged_drafts import merge
from elastic_public_drafts import (
    ANCHORS, AUTHOR_CODE, AUTHOR_WEIGHTS, BASE_SHA, EXPECTED, MANIFEST, TOKENS,
    digest, draft_batch, load_drafter,
)


NATIVE = Path("evidence/223/native.jsonl")
OLD_WORDS = Path("evidence/220/native-index.json")
OLD_PREDICTIONS = Path("evidence/220/merged.jsonl")
HORIZONS = {16122: 37, 16125: 21, 16134: 18, 16150: 8}
EXPECTED_INPUTS = {
    NATIVE: "0496ec2568519fa5a47f1dc2d63c3d4601687f1fd8473947ffd59f55d6a1f6f2",
    OLD_WORDS: "97aa1126908d7cc6493d2c54ca783b22ddeed8660d286cee9d41ab435a9c8e27",
    OLD_PREDICTIONS: "a0758ab2e2120785d47e243e88d5b1648c4cd400ab68d3c056def289fc693fe2",
}


def main(model, author, output):
    assert all(os.environ.get(k) == "" for k in ("CUDA_VISIBLE_DEVICES", "MUSA_VISIBLE_DEVICES"))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(219)
    assert all(digest(path) == expected for path, expected in EXPECTED_INPUTS.items())
    native = [json.loads(line) for line in NATIVE.read_bytes().splitlines()]
    manifest = json.loads(MANIFEST.read_bytes())
    meta = {r["row"]: r for r in manifest["requests"]}
    assert native[-1]["kind"] == "complete"
    assert native[0]["manifest_sha256"] == digest(MANIFEST)
    assert native[0]["token_cache_sha256"] == digest(TOKENS) == manifest["token_cache_sha256"]
    tokens = json.loads(TOKENS.read_bytes())
    words = {n["row"]: n["words"] for n in native if n["kind"] == "native"}
    words[16150] = json.loads(OLD_WORDS.read_bytes())["rows"]["16150"]["words"]
    control = next(x for x in map(json.loads, OLD_PREDICTIONS.read_bytes().splitlines())
                   if x.get("row") == 16150 and x["kind"] == "proposals" and x["first"] == 0)
    with output.open("x", buffering=1) as stream, torch.inference_mode():
        def emit(**fields):
            stream.write(json.dumps(fields, separators=(",", ":")) + "\n")

        dr = load_drafter(SimpleNamespace(model=model, author=author))
        merged, weight_bytes = merge(dr)
        emit(kind="setup", torch=str(torch.__version__), model_sha256=BASE_SHA, author_code=AUTHOR_CODE,
             author_weights=AUTHOR_WEIGHTS, author_files=EXPECTED, merged_projection_bytes=weight_bytes,
             manifest_sha256=digest(MANIFEST), cache_sha256=digest(TOKENS), threads=torch.get_num_threads(),
             source_sha256={str(p): h for p, h in EXPECTED_INPUTS.items()}, horizons=HORIZONS)
        for row, horizon in HORIZONS.items():
            prompt = tokens[str(row)]["ouro"]
            request = meta[row]
            target = words[row]
            assert len(target) >= horizon + 1 and len(prompt) == request["models"]["ouro"]["tokens"]
            dr.ouro.R = merged.ouro.R = request["ouro_depth"]
            padded = len(prompt) + request["output_budget"] - 1
            inputs = torch.zeros((1, padded), dtype=torch.long)
            past = prompt + target[:-1]
            inputs[0, :len(past)] = torch.tensor(past)
            _, cache = dr.ouro.forward_context(inputs, logits=False)
            for start in range(0, horizon, ANCHORS):
                anchors = list(range(start, min(horizon, start + ANCHORS)))
                active = len(anchors)
                anchors += [anchors[-1]] * (ANCHORS - active)
                cuts = [len(prompt) + a for a in anchors]
                roots = [target[a] for a in anchors]
                predicted, scores = draft_batch(merged, cache, cuts, roots)
                if row == 16122 and start == 0:
                    # Slot 7 sees only KV before its cut and its own anchor ID.
                    hidden_from = cuts[7]
                    changed = inputs.clone()
                    changed[:, hidden_from:] = (changed[:, hidden_from:] + 1) % dr.V
                    _, different = dr.ouro.forward_context(changed, logits=False)
                    assert all(torch.equal(a[:, :, :hidden_from], b[:, :, :hidden_from])
                               for x, y in zip(cache, different, strict=True) for a, b in zip(x, y, strict=True))
                    other_roots = [(word + 1) % dr.V for word in roots[:7]] + roots[7:]
                    again = draft_batch(merged, different, cuts, other_roots)
                    assert torch.equal(again[0][7], predicted[7]) and torch.equal(again[1][7], scores[7])
                    emit(kind="future_control", row=row, anchor=7, altered_input_count=padded-hidden_from,
                         altered_siblings=7, equal_prefix_tensors=2*len(cache), equal_slots=merged.k)
                    del different
                if row == 16150:
                    assert predicted.tolist() == control["ids"] and scores.tolist() == control["probabilities"]
                    emit(kind="previous_run_control", row=row, anchors=active, same_ids_and_scores=active*merged.k)
                emit(kind="proposals", row=row, first=start, depth=request["ouro_depth"],
                     ids=predicted[:active].tolist(), probabilities=scores[:active].tolist())
            del cache
        emit(kind="complete", horizons=HORIZONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "author", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.model, args.author, args.output)
