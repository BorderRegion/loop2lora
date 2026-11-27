"""Paired low-concurrency Ouro service on disjoint, naturally terminating development requests."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from elastic_ouro_bucket import OuroStore
from elastic_ouro_serve import prepare, select_cohort, serve
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers

    if args.groups < 3 or args.concurrency < 1 or args.offset < 0:
        raise ValueError("use at least three independent cohorts and a positive concurrency")
    policies = [(1,0)] + [tuple(map(int, item.split("/"))) for item in args.static]
    if len(set(policies)) != len(policies) or any(
            not (0<d<args.depth and 0<w<=4) for d,w in policies[1:]):
        raise ValueError("expected distinct draft-depth/window pairs within the registered grid")
    manifest = json.loads(args.manifest.read_bytes())
    raw = args.tokens.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["token_cache_sha256"]:
        raise ValueError("prompt token cache differs from the registered data")
    inputs = json.loads(raw)
    size = args.groups*args.concurrency
    selected = select_cohort(manifest["requests"],args.depth,size+args.offset,args.length)[args.offset:]
    if len(selected) != size:
        raise ValueError("too few independent development requests")
    groups = [selected[i:i+args.concurrency] for i in range(0,size,args.concurrency)]
    capacities = [max(group[i]["models"]["ouro"]["tokens"] + min(args.limit,group[i]["output_budget"])
                      for group in groups) for i in range(args.concurrency)]
    model, _, source = load_ouro(args.model_dir,"musa")
    model.config.total_ut_steps = model.model.total_ut_steps = args.depth
    if hasattr(torch.musa,"set_per_process_memory_fraction"):
        torch.musa.set_per_process_memory_fraction(42*2**30/torch.musa.get_device_properties(0).total_memory)
    with args.output.open("x",buffering=1) as out:
        def emit(**fields):
            out.write(json.dumps(fields,allow_nan=False,separators=(",",":"))+"\n")

        emit(kind="setup",depth=args.depth,concurrency=args.concurrency,mode=args.mode,limit=args.limit,
             policies=policies,group_rows=[[r["row"] for r in g] for g in groups],capacities=capacities,
             manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),torch=str(torch.__version__),
             torch_musa=str(torch_musa.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name(0),
             scope="same actual native prefill per request, strict suffix audit, closed decode, no arrival queue")
        store = OuroStore(model,capacities,args.depth)
        programs = {}
        for index, group in enumerate(groups):
            cohort = []
            for slot,row in enumerate(group):
                ids = inputs[str(row["row"])]["ouro"]
                if token_sha(ids)!=row["models"]["ouro"]["sha256"]:
                    raise ValueError(f"different token IDs at Azure row {row['row']}")
                mode = row["mode"] if args.mode=="mixed" else args.mode
                info = prepare(model,row,ids,mode,args.limit)
                store.seed(slot,info.pop("prefix"),len(ids))
                cohort.append(info)
            rotate = index % len(policies)
            order = policies[rotate:] + policies[:rotate]
            emit(kind="group",index=index,block=index%3,rows=[r["row"] for r in group],
                 lengths=[x["length"] for x in cohort],first=[x["first"] for x in cohort],
                 native_prefill_ms=[x["prefill_ttft_ms"] for x in cohort],timed_order=order,
                 reference=[dict(words=x["words"],kv=x["kv"],logits=x["logits"]) for x in cohort])

            def emit_arm(**fields):
                emit(group=index,block=index%3,**fields)

            for audit, sequence in ((True,reversed(order)),(False,order)):
                for proposal,window in sequence:
                    ok = serve(model,source,store,programs,cohort,proposal,window,audit,emit_arm,
                               observe_margins=bool(window and audit))
                    if not ok:
                        raise ValueError(f"mismatched suffix in group {index}, depth/window {proposal}/{window}")
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model_dir","manifest","tokens","output"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--depth",type=int,default=4)
    parser.add_argument("--concurrency",type=int,default=1)
    parser.add_argument("--groups",type=int,required=True)
    parser.add_argument("--length",type=int,default=512)
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--limit",type=int,default=32)
    parser.add_argument("--mode",choices=("greedy","sampling","mixed"),default="greedy")
    parser.add_argument("--static",nargs="+",default=["1/1","1/2","1/4","2/2"])
    main(parser.parse_args())
