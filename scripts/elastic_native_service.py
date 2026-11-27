"""Compare native CDB execution backends at real two-client delivery clocks."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_block_trial import decode, select_panel
from elastic_copy_verify import poison_tail
from elastic_native_graph import BulkBucket, CompositeBucket
from elastic_owned_kv import ContiguousOwnedBucket, EagerOwnedBucket, OwnedBucket, OwnedStore
from elastic_ouro_bucket import OuroBucket, OuroStore
from elastic_ouro_serve import prepare
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


def counters(programs):
    return {str(width):{attr:getattr(bucket,attr) for attr in
                        ("cold_ms","attention_captures","evictions","builds","updates","rebuilds",
                         "parent_ms","update_api","update_error") if hasattr(bucket,attr)}
            for (width,_),bucket in programs.items()}


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    factories = dict(current=OuroBucket,bulk=BulkBucket,child=CompositeBucket,owned=OwnedBucket,
                     owned_eager=EagerOwnedBucket,owned_copy=ContiguousOwnedBucket)
    data = args.manifest.read_bytes()
    manifest = json.loads(data)
    tokens_raw = args.tokens.read_bytes()
    if hashlib.sha256(tokens_raw).hexdigest() != manifest["token_cache_sha256"]:
        raise ValueError("prompt token cache changed")
    ids = json.loads(tokens_raw)
    props = torch.musa.get_device_properties(0)
    torch.musa.set_per_process_memory_fraction(42*2**30/props.total_memory)
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",panels=args.panels,backends=args.backends,limit=args.limit,
             model_revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1",batch=2,layout="causal_block",
             torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__,device=torch.musa.get_device_name(0),
             manifest_sha256=hashlib.sha256(data).hexdigest(),token_cache_sha256=manifest["token_cache_sha256"])
        model,_,source = load_ouro(args.model_dir,"musa")
        model.config.total_ut_steps = model.model.total_ut_steps = 4
        eos = model.config.eos_token_id
        stops = {eos} if isinstance(eos,int) else set(eos or [])
        for panel in args.panels:
            rows = select_panel(manifest,panel)
            prompts = [ids[str(r["row"])]["ouro"] for r in rows]
            capacity = [len(p)+args.limit for p in prompts]
            routed = OuroStore(model,capacity,4) if any(not b.startswith("owned") for b in args.backends) else None
            owned = OwnedStore(model,capacity,4) if any(b.startswith("owned") for b in args.backends) else None
            cohort = []
            for slot,(r,prompt) in enumerate(zip(rows,prompts,strict=True)):
                if token_sha(prompt)!=r["models"]["ouro"]["sha256"]:
                    raise ValueError("prompt does not match manifest")
                info = prepare(model,r,prompt,r["mode"],args.limit,retain_kv_reference=True)
                info["serial_priority"] = (r["slo"]!="relaxed",len(prompt),r["row"])
                prefix = info.pop("prefix")
                install = {}
                for name,bank in (("routed",routed),("owned",owned)):
                    if bank is not None:
                        torch.musa.synchronize()
                        begin = perf_counter_ns()
                        bank.seed(slot,prefix,len(prompt))
                        torch.musa.synchronize()
                        install[name] = perf_counter_ns()-begin
                cohort.append((slot,info))
                emit(kind="reference",panel=panel,row=r["row"],length=len(prompt),mode=r["mode"],seed=r["seed"],
                     limit=info["limit"],words=info["words"],logits=info["logits"],kv=info["kv"],
                     eos=sorted(stops),prefill_ms=info["prefill_ttft_ms"],bank_install_ns=install)
                del prefix
            programs = {b:{} for b in args.backends}
            disabled = set()
            for order,backends in enumerate([args.backends,list(reversed(args.backends))]):
                for backend in backends:
                    if backend in disabled:
                        continue
                    use_owned = backend.startswith("owned")
                    bank = owned if use_owned else routed
                    try:
                        result = decode(model,source,bank,programs[backend],cohort,prompts,"cdb","causal_block",
                                        stops,None,{},bucket_factory=factories[backend],
                                        clear_tail=OwnedStore.clear if use_owned else poison_tail)
                    except RuntimeError as e:
                        if backend!="child" or not str(e).startswith("musaGraph"):
                            raise
                        emit(kind="unsupported",panel=panel,backend=backend,error=str(e),
                             counters=counters(programs[backend]))
                        disabled.add(backend)
                        continue
                    emit(kind="arm",panel=panel,arm=backend,order=order,**result,counters=counters(programs[backend]))
                    if result["failures"]:
                        if backend=="current":
                            raise ValueError("reference CDB differed from the published continuation")
                        disabled.add(backend)
            for store in programs.values():
                for bucket in store.values():
                    if hasattr(bucket,"close"):
                        bucket.close()
            programs.clear()
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model_dir","manifest","tokens","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--panels",nargs="+",choices=("dev","hold2","hold3"),default=["dev"])
    p.add_argument("--backends",nargs="+",choices=("current","bulk","child","owned","owned_eager","owned_copy"),
                   default=["current","bulk","child"])
    p.add_argument("--limit",type=int,required=True)
    main(p.parse_args())
