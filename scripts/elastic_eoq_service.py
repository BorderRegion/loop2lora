"""Run counterfactual control tests or paid PackLoop/CDB on two real Ouro clients."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import torch

from elastic_block_trial import select_panel
from elastic_eoq import PackedPlan
from elastic_native_graph import BulkBucket
from elastic_ouro_bucket import OuroStore
from elastic_ouro_serve import prepare
from elastic_pack_service import run_arm
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    raw = args.manifest.read_bytes()
    data = json.loads(raw)
    token_bytes = args.tokens.read_bytes()
    if hashlib.sha256(token_bytes).hexdigest() != data["token_cache_sha256"]:
        raise ValueError("unexpected token source")
    ids = json.loads(token_bytes)
    rows = select_panel(data, args.panel)
    device = torch.musa.get_device_properties(0)
    torch.musa.set_per_process_memory_fraction(42*2**30/device.total_memory)
    with args.output.open("x", buffering=1) as out:
        def emit(**fields):
            out.write(json.dumps(fields, allow_nan=False, separators=(",", ":"))+"\n")
        emit(kind="setup", panel=args.panel, probe=args.probe, limit=args.limit, layouts=args.layouts,
             manifest_sha256=hashlib.sha256(raw).hexdigest(), token_sha256=data["token_cache_sha256"],
             model_revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", group=[r["row"] for r in rows],
             torch=str(torch.__version__), torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__, device=torch.musa.get_device_name(0))
        model, _, source = load_ouro(args.model_dir, "musa")
        model.config.total_ut_steps = model.model.total_ut_steps = 4
        eos = model.config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos or [])
        bank = OuroStore(model, [r["models"]["ouro"]["tokens"]+args.limit for r in rows], 4)
        cohort = []
        for slot, row in enumerate(rows):
            prompt = ids[str(row["row"])]["ouro"]
            if token_sha(prompt) != row["models"]["ouro"]["sha256"]:
                raise ValueError("prompt was replaced")
            info = prepare(model, row, prompt, row["mode"], args.limit, retain_kv_reference=True)
            bank.seed(slot, info.pop("prefix"), len(prompt))
            cohort.append((prompt, info))
            emit(kind="reference", row=row["row"], length=len(prompt), mode=row["mode"], seed=row["seed"],
                 words=info["words"], logits=info["logits"], kv=info["kv"], eos=sorted(stops),
                 native_prefill_ms=info["prefill_ttft_ms"])
        for layout in args.layouts:
            table = None
            if args.probe:
                arms = [(p, w) for w in args.widths for p in ("force_pipeline", "force_blocks")]
                orders = [arms]
            else:
                if args.calibrate:
                    from elastic_eoq_cost import calibration
                    previous = json.loads(args.extend_costs.read_bytes()) if args.extend_costs else None
                    table = calibration(model, source, layout, emit, bank, [len(p) for p, _ in cohort], previous)
                    if args.extend_costs:
                        table["previous_sha256"] = hashlib.sha256(args.extend_costs.read_bytes()).hexdigest()
                    if args.costs.exists():
                        raise ValueError("refusing to overwrite installed engine calibration")
                    args.costs.write_text(json.dumps(table, indent=2)+"\n")
                else:
                    table = json.loads(args.costs.read_bytes())
                if table["layout"] != layout or table["model_revision"] != "574fa66cb8bf5abdc979642d01cf2b79b16bfab1":
                    raise ValueError("unexpected calibration")
                emit(kind="controller_prices", sha256=hashlib.sha256(args.costs.read_bytes()).hexdigest(),
                     profiles=list(table["profiles"]))
                arms = [("cdb", 1)]
                for w in args.widths:
                    if not args.without_pipeline:
                        arms.append(("pipeline", w))
                    if f"2x{w}" in table["profiles"]:
                        arms.append(("eoq", w))
                orders = [arms, list(reversed(arms))]
            programs = {arm: {} for arm in arms}
            disabled = set()
            for order, entries in enumerate(orders):
                for policy, width in entries:
                    if (policy, width) in disabled:
                        continue
                    def emit_arm(**r):
                        emit(order=order, shallow_width=width, panel=args.panel, **r)
                    plan = None if policy == "cdb" else PackedPlan(4, width, policy, table)
                    ok = run_arm(model, source, bank, programs[policy, width], cohort, stops, policy,
                                 layout, emit_arm, pack_plan=plan, max_physical_width=64,
                                 bucket_factory=partial(BulkBucket, max_attention_graphs=32))
                    if not ok:
                        disabled.add((policy, width))
                        if policy == "cdb":
                            emit(kind="invalid_reference_layout", layout=layout)
                            break
                if ("cdb", 1) in disabled:
                    break
            programs.clear()
        emit(kind="complete", peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "manifest", "tokens", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--panel", required=True, choices=("dev", "hold2", "hold3"))
    p.add_argument("--layouts", nargs="+", required=True, choices=("width_groups", "separate_groups"))
    p.add_argument("--widths", nargs="+", type=int, default=[3], choices=(3, 8))
    p.add_argument("--limit", required=True, type=int)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--costs", type=Path)
    p.add_argument("--extend-costs", type=Path)
    p.add_argument("--without-pipeline", action="store_true")
    args = p.parse_args()
    if args.probe and (args.calibrate or args.costs) or not args.probe and (args.costs is None or len(args.layouts) != 1):
        p.error("a paid trial requires the engine's calibration and one fixed layout")
    if args.extend_costs and not args.calibrate:
        p.error("--extend-costs needs --calibrate")
    main(args)
