"""Measure isolated native request clocks to set the frozen Gate 0 TTFT and ITL deadlines."""

import argparse
from copy import deepcopy
import gc
import hashlib
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_ouro_reference import Deliveries, fresh_cache
from elastic_trace_prompts import token_sha


EDGES = [512,1024,2048,4096]


def choose(rows, model, depth):
    selected = []
    lower = 0
    for upper in EDGES:
        pool = sorted((r for r in rows if r["split"]=="development" and r[model+"_depth"]==depth
                       and lower<r["models"][model]["tokens"]<=upper),
                      key=lambda r:(r["models"][model]["tokens"],r["row"]))
        if len(pool)<3:
            raise ValueError(f"fewer than three calibration inputs at depth {depth} up to length {upper}")
        selected.extend((upper,pool[len(pool)*q//4]) for q in (1,2,3))
        lower=upper
    return selected


def generate(model, family, row, ids, count, absolute=False, release_free=False, *, stop_after=None,
             cache_storage="native"):
    depth = row[family+"_depth"]
    opts = deepcopy(model.generation_config)
    opts.max_new_tokens = min(count,row["output_budget"])
    opts.do_sample = row["mode"]=="sampling"
    opts.use_cache = True
    if opts.do_sample:
        opts.temperature,opts.top_p,opts.top_k = .8,.95,0
    if opts.pad_token_id is None:
        opts.pad_token_id = opts.eos_token_id[0] if isinstance(opts.eos_token_id,list) else opts.eos_token_id
    if family=="ouro":
        if cache_storage!="native":
            raise ValueError("Prefill-owned dynamic cache requires Huginn")
        model.config.total_ut_steps = model.model.total_ut_steps = depth
        native = dict(past_key_values=fresh_cache(depth,len(model.model.layers)),exit_at_step=depth-1,
                      logits_to_keep=1)
    else:
        from elastic_huginn_cache import full_cache
        source = import_module(type(model).__module__)
        native = dict(past_key_values=full_cache(source,cache_storage),num_steps=depth)
    if stop_after is not None:
        if not 1 <= stop_after <= opts.max_new_tokens:
            raise ValueError("prefix collection must end within the request's public output budget")
        if stop_after < opts.max_new_tokens:
            from transformers.generation.stopping_criteria import StoppingCriteriaList

            def collected(input_ids, scores, **kwargs):
                return input_ids.shape[-1] >= len(ids) + stop_after

            native["stopping_criteria"] = StoppingCriteriaList([collected])
    tensor = torch.tensor([ids],device="musa")
    sink = Deliveries(ids)
    torch.manual_seed(row["seed"])
    torch.musa.manual_seed(row["seed"])
    torch.musa.synchronize()
    cleanup_ns = 0
    if release_free:
        cleanup_start = perf_counter_ns()
        gc.collect()
        torch.musa.empty_cache()
        torch.musa.synchronize()
        cleanup_ns = perf_counter_ns()-cleanup_start
    start = perf_counter_ns()
    generated = model.generate(input_ids=tensor,generation_config=opts,streamer=sink,**native)
    torch.musa.synchronize()
    elapsed = perf_counter_ns()-start
    if not sink.clock or generated[0,len(ids):].tolist()!=sink.words:
        raise ValueError("CPU streamer differs from official generated sequence")
    delivery={"cpu_delivery_ns":sink.clock} if absolute else {}
    if release_free:
        delivery["precall_cleanup_ns"] = cleanup_ns
    return dict(row=row["row"],depth=depth,length=len(ids),mode=row["mode"],seed=row["seed"],**delivery,
                words=sink.words,eos=opts.eos_token_id,ttft_ns=sink.clock[0]-start,
                itl_ns=[b-a for a,b in zip(sink.clock,sink.clock[1:])],elapsed_ns=elapsed)


def load_native(family,model_dir):
    if family=="ouro":
        from ouro_frontier import load_ouro
        model,_,_=load_ouro(model_dir,"musa")
    else:
        from huginn_runtime import load_model
        model,_=load_model(model_dir,"musa")
    if hasattr(torch.musa,"set_per_process_memory_fraction"):
        torch.musa.set_per_process_memory_fraction(42*2**30/torch.musa.get_device_properties(0).total_memory)
    return model


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers

    raw = args.tokens.read_bytes()
    manifest = json.loads(args.manifest.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=manifest["token_cache_sha256"]:
        raise ValueError("input cache disagrees with manifest")
    inputs = json.loads(raw)
    if args.family!="huginn" and args.cache_storage!="native":
        raise ValueError("Prefill-owned dynamic cache requires Huginn")
    depths=(4,8) if args.family=="ouro" else (16,32)
    groups = [choose(manifest["requests"],args.family,d) for d in depths]
    inherited={}
    parent_sha=None
    if args.resume_from:
        previous=args.resume_from.read_bytes()
        parent_sha=hashlib.sha256(previous).hexdigest()
        records=[json.loads(s) for s in previous.splitlines()]
        header=records[0]
        if (header["model"]!=args.family or header.get("cache_storage","native")!=args.cache_storage
                or header["rows"]!=[[r["row"] for _,r in g] for g in groups]
                or header["manifest_sha256"]!=hashlib.sha256(args.manifest.read_bytes()).hexdigest()):
            raise ValueError("calibration continuation differs from its source")
        inherited={r["row"]:r for r in records if r["kind"]=="request"}
    model=load_native(args.family,args.model_dir)
    with args.output.open("x",buffering=1) as out:
        def emit(**record):
            out.write(json.dumps(record,allow_nan=False)+"\n")

        emit(kind="setup",model=args.family,depths=depths,bins=EDGES,torch=str(torch.__version__),
             **({"cache_storage":args.cache_storage} if args.cache_storage!="native" else {}),
             torch_musa=str(torch_musa.__version__),transformers=transformers.__version__,
             manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
             rows=[[r["row"] for _,r in group] for group in groups],parent_sha256=parent_sha,
             release_free_for_new_cases=args.release_free,previously_measured=sorted(inherited))
        first=groups[0][0][1]
        try:
            warm=generate(model,args.family,first,inputs[str(first["row"])][args.family][:64],2,cache_storage=args.cache_storage)
        except Exception as err:
            emit(kind="failure",during="warmup",row=first["row"],error=repr(err)[:600])
            raise
        emit(kind="warmup",**warm)
        failures=[]
        for pair in zip(*groups,strict=True):
            for upper,row in pair:
                if row["row"] in inherited:
                    emit(**inherited[row["row"]])
                    continue
                ids=inputs[str(row["row"])][args.family]
                if token_sha(ids)!=row["models"][args.family]["sha256"]:
                    raise ValueError(f"different tokenization at Azure row {row['row']}")
                try:
                    result=generate(model,args.family,row,ids,6,release_free=args.release_free,cache_storage=args.cache_storage)
                except Exception as err:
                    emit(kind="failure",row=row["row"],depth=row[args.family+"_depth"],
                         upper=upper,error=repr(err)[:600])
                    if args.release_free and isinstance(err,torch.OutOfMemoryError):
                        failures.append(row["row"])
                        continue
                    raise
                emit(kind="request",upper=upper,**result)
        emit(kind="complete" if not failures else "capacity_limited",unavailable=failures,
             peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=("ouro","huginn"))
    for field in ("model_dir","manifest","tokens","output"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--resume-from",type=Path)
    parser.add_argument("--release-free",action="store_true")
    parser.add_argument("--cache-storage",choices=("native","prefill-owned"),default="native")
    main(parser.parse_args())
