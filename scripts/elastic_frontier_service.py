"""Run paid optional readouts and native terminal generation on identical Ouro requests."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_block_trial import select_panel
from elastic_copy_verify import compare, poison_tail
from elastic_frontier_read import FrontierReads
from elastic_native_graph import BulkBucket
from elastic_ouro_bucket import OuroStore
from elastic_ouro_serve import prepare
from elastic_pack_service import PackedRequest, execute_tick
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
FACTORY = partial(BulkBucket,max_attention_graphs=32)


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(model,source,bank,programs,prompts,infos,stops,policy,first_pair,emit,order):
    lanes = [PackedRequest(s,p,info,4,stops) for s,(p,info) in enumerate(zip(prompts,infos,strict=True))]
    for lane in lanes:
        poison_tail(bank,lane.slot,len(lane.ids))
    plan = FrontierReads(policy)
    cold = sum(p.cold_ms for p in programs.values())
    torch.musa.synchronize()
    begin = perf_counter_ns()
    ticks = []
    while active := [l for l in lanes if not l.done() and not (first_pair and l.head>=1)]:
        start = perf_counter_ns()
        tasks, control = plan.plan(active,start-begin)
        tick = execute_tick(model,source,bank,programs,tasks,"frontier","width_groups",None,False,begin,
                            bucket_factory=FACTORY,max_physical_width=64,optional_reads=set(control["selected"]))
        # Host-return timestamps include synchronization only where native sampling or graph capture requires it.
        ticks.append(dict(**control,**tick,host_return_ns=perf_counter_ns()-begin))
    torch.musa.synchronize()
    elapsed = perf_counter_ns()-begin
    emit(kind="service",policy=policy,order=order,elapsed_ns=elapsed,
         capture_ms=sum(p.cold_ms for p in programs.values())-cold,ticks=ticks,
         clients=[dict(row=l.info["row"],words=l.words,delivery_ns=l.deliveries) for l in lanes])
    for lane in lanes:
        checks = [compare(lane.info,j,word,score,bank.position(lane.slot,len(lane.ids)+j-1),bank.layers)
                  for j,(word,score) in enumerate(zip(lane.words[1:],lane.scores,strict=True),1)]
        expected = lane.info["words"][:2] if first_pair else lane.info["words"]
        matched = lane.words==expected and all("error" not in r for r in checks)
        emit(kind="audit",policy=policy,order=order,row=lane.info["row"],matched=matched,checks=checks)
        if not matched:
            raise ValueError("frontier policy changed the native suffix")


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    manifest = json.loads(args.manifest.read_bytes())
    tokens = json.loads(args.tokens.read_bytes())
    if file_sha(args.tokens)!=manifest["token_cache_sha256"]:
        raise ValueError("changed prompt IDs")
    bounds = json.loads(args.deadlines.read_bytes())
    if bounds["manifest_sha256"]!=file_sha(args.manifest):
        raise ValueError("changed deadline calibration")
    table = next(p["deadline_table"] for p in bounds["panels"] if p["model"]=="ouro")
    rows = select_panel(manifest,args.panel)
    prompts = [tokens[str(row["row"])]["ouro"] for row in rows]
    for row,prompt in zip(rows,prompts,strict=True):
        if token_sha(prompt)!=row["models"]["ouro"]["sha256"]:
            raise ValueError("changed selected prompt")
    props = torch.musa.get_device_properties(0)
    torch.musa.set_per_process_memory_fraction(42*2**30/props.total_memory)
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",panel=args.panel,mode=args.mode,limit=args.limit,group=[r["row"] for r in rows],
             revision=REVISION,manifest_sha256=file_sha(args.manifest),tokens_sha256=manifest["token_cache_sha256"],
             deadlines_sha256=file_sha(args.deadlines),torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__,gpu=torch.musa.get_device_name(0))
        model,_,source = load_ouro(args.model_dir,"musa")
        model.config.total_ut_steps = model.model.total_ut_steps = 4
        emit(kind="model_loaded")
        stops = model.config.eos_token_id
        stops = set(stops if isinstance(stops,list) else [stops])
        bank = OuroStore(model,[len(prompt)+args.limit for prompt in prompts],4)
        if args.mode=="paid":
            if not args.snapshot or not args.snapshot_sha or file_sha(args.snapshot)!=args.snapshot_sha:
                raise ValueError("paid execution needs the same registered native snapshot")
            state = torch.load(args.snapshot,map_location="cpu",weights_only=True,mmap=True)
            if (state["group"]!=[r["row"] for r in rows] or state["revision"]!=REVISION
                    or state["limit"]!=args.limit or state["manifest"]!=file_sha(args.manifest)):
                raise ValueError("snapshot is not the requested original prefill")
            for arena,name in ((bank.keys,"keys"),(bank.values,"values")):
                if arena.shape!=state[name].shape or arena.dtype!=state[name].dtype:
                    raise ValueError("incompatible snapshot arena")
                arena.copy_(state[name])
            infos = state["infos"]
            emit(kind="snapshot_restored",sha256=args.snapshot_sha)
        else:
            bank.keys.zero_()
            bank.values.zero_()
            infos = []
            for slot,(row,prompt) in enumerate(zip(rows,prompts,strict=True)):
                info = prepare(model,row,prompt,row["mode"],args.limit,retain_kv_reference=True)
                bank.seed(slot,info.pop("prefix"),len(prompt))
                infos.append(info)
        for row,prompt,info in zip(rows,prompts,infos,strict=True):
            deadline = min((d for d in table if d["depth"]==4 and d["slo"]==row["slo"] and d["upper"]>=len(prompt)),
                           key=lambda d:d["upper"])
            info["itl_ns"] = deadline["itl_ns"]
            if (info["row"],info["mode"])!=(row["row"],row["mode"]):
                raise ValueError("native reference has a different request or sampler")
            emit(kind="reference",row=row["row"],length=len(prompt),mode=info["mode"],seed=row["seed"],
                 words=info["words"],logits=info["logits"],kv=info["kv"],itl_ns=info["itl_ns"],
                 prefill_ms=info["prefill_ttft_ms"])
        if args.snapshot and args.mode=="semantic":
            args.snapshot.parent.mkdir(parents=True,exist_ok=True)
            tmp = args.snapshot.with_suffix(".partial")
            torch.save(dict(keys=bank.keys.cpu(),values=bank.values.cpu(),infos=infos,revision=REVISION,
                            group=[r["row"] for r in rows],limit=args.limit,manifest=file_sha(args.manifest)),tmp)
            tmp.replace(args.snapshot)
            emit(kind="snapshot_saved",size=args.snapshot.stat().st_size,sha256=file_sha(args.snapshot))
        programs = {}
        if args.mode=="paid":
            arms = ["cdb","cdb","one_read","one_launch","one_launch","one_read","cdb"]
            first = True
        else:
            arms = ["cdb","fixed","uniform","deadline","one_read","one_launch"]
            first = False
        for order,policy in enumerate(arms):
            run(model,source,bank,programs,prompts,infos,stops,policy,
                first or policy in ("one_read","one_launch"),emit,order)
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir","manifest","tokens","deadlines","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--panel",required=True,choices=("dev","hold2","hold3"))
    p.add_argument("--mode",required=True,choices=("semantic","paid"))
    p.add_argument("--limit",type=int,default=8)
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--snapshot-sha")
    main(p.parse_args())
