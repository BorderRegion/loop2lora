"""Collect a registered prefix of official Ouro generation at its original public output limit."""

import argparse
import json
from pathlib import Path

import torch
import torch_musa
import transformers

from elastic_slo_native import generate, load_native
from elastic_trace_prompts import token_sha
from elastic_frontier_service import file_sha


@torch.inference_mode()
def main(args):
    plan = json.loads(args.plan.read_bytes())
    raw = json.loads(args.manifest.read_bytes())
    manifest_sha, token_cache_sha = file_sha(args.manifest), file_sha(args.tokens)
    assert manifest_sha == plan["manifest_sha256"] and token_cache_sha == raw["token_cache_sha256"]
    assert token_cache_sha == plan["token_cache_sha256"]
    weights = file_sha(args.model / "model.safetensors")
    assert weights == plan["model_weight_sha256"]
    spec = {row["row"]: row for row in raw["requests"]}
    ids = json.loads(args.tokens.read_bytes())
    with args.output.open("x", buffering=1) as handle:
        def emit(kind, **values):
            handle.write(json.dumps(dict(kind=kind, **values), separators=(",", ":"), allow_nan=False) + "\n")

        emit("setup", model_revision=plan["model_revision"], model_weight_sha256=weights,
             manifest_sha256=manifest_sha, token_cache_sha256=token_cache_sha, plan_sha256=file_sha(args.plan),
             model_config_sha256=file_sha(args.model / "config.json"),
             modeling_sha256=file_sha(args.model / "modeling_ouro.py"), torch=str(torch.__version__),
             torch_musa=str(torch_musa.__version__), transformers=transformers.__version__,
             device=torch.musa.get_device_name(0))
        torch.musa.set_per_process_memory_fraction(42 * 2**30 / torch.musa.get_device_properties(0).total_memory)
        model = load_native("ouro", args.model)
        for kind, rows in (("control", plan["controls"]), ("native", plan["queries"])):
            for request in rows:
                row, limit = request["row"], request["words"]
                prompt = ids[str(row)]["ouro"]
                token_hash = token_sha(prompt)
                assert token_hash == spec[row]["models"]["ouro"]["sha256"]
                emit("begin", row=row, limit=limit)
                result = generate(model, "ouro", spec[row], prompt, spec[row]["output_budget"], stop_after=limit)
                eos = result.pop("eos")
                stops = eos if isinstance(eos, list) else [eos]
                words = result["words"]
                assert len(words) == limit or words[-1] in stops
                assert all(w not in stops for w in words[:-1])
                emit(kind, **result, eos=stops, limit=limit, public_cap=spec[row]["output_budget"],
                     token_sha256=token_hash, peak_reserved_bytes=torch.musa.max_memory_reserved())
        emit("complete", peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "manifest", "tokens", "plan", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
