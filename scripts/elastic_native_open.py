"""Run a feasible published single-request admission policy on an independent wall-clock arrival stream."""

import argparse
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import perf_counter_ns, sleep

import torch

from elastic_admission import cost, priority
from elastic_slo_native import generate, load_native
from elastic_trace_prompts import token_sha


class TimedArrivals:
    def __init__(self, rows, scale):
        self.queue=Queue()
        self.epoch=perf_counter_ns()+50_000_000
        self.ready={r["row"]:self.epoch+scale*r["arrival_100ns"]*100 for r in rows}
        self.thread=Thread(target=self.offer,args=(rows,),daemon=True)
        self.thread.start()

    def offer(self,rows):
        for row in rows:
            remaining=self.ready[row["row"]]-perf_counter_ns()
            if remaining>0:
                sleep(remaining/1e9)
            self.queue.put((row,perf_counter_ns()))

    def receive(self,block):
        offers=[self.queue.get()] if block else []
        while True:
            try:
                offers.append(self.queue.get_nowait())
            except Empty:
                return offers


def replay(model, family, rows, inputs, table, scale, emit, decline_unpriced=False,rule=None):
    stream=TimedArrivals(rows,scale)
    epoch,ready=stream.epoch,stream.ready
    waiting=[]
    finished=accepted=successes=0
    quarter=rows[0]["quarter"]
    cutoff=rule and rule["cutoff_ns"]
    order=rule["order"] if rule else "edf"
    while finished<len(rows):
        for row,ingress in stream.receive(not waiting):
            rid=row["row"]
            prediction=cost(row,family,table)
            if prediction is None:
                if not decline_unpriced:
                    raise ValueError("offer has no native deadline table")
                emit(kind="arrival",quarter=quarter,row=rid,external_ns=ready[rid]-epoch,
                     observed_ingress_ns=ingress-epoch,ttft_due_ns=None,itl_limit_ns=None)
                emit(kind="rejected",quarter=quarter,row=rid,time_ns=perf_counter_ns()-epoch,
                     reason="uncalibrated_native_slo")
                finished+=1
                continue
            typical,work,limit=prediction
            due=ready[rid]+limit["ttft_ns"]
            emit(kind="arrival",quarter=quarter,row=rid,external_ns=ready[rid]-epoch,
                 observed_ingress_ns=ingress-epoch,ttft_due_ns=due-epoch,itl_limit_ns=limit["itl_ns"])
            if cutoff is not None and work>cutoff:
                emit(kind="rejected",quarter=quarter,row=rid,time_ns=perf_counter_ns()-epoch,
                     reason="development_duration_cutoff",predicted_work_ns=work)
                finished+=1
                continue
            waiting.append((due,rid,row,typical,limit,work))
        if not waiting:
            continue
        waiting.sort(key=lambda item:priority(order,item[0],item[5],item[1]))
        due,rid,row,typical,limit,_=waiting.pop(0)
        start=perf_counter_ns()
        if start+typical>due:
            emit(kind="rejected",quarter=quarter,row=rid,time_ns=start-epoch,
                 reason="deadline_elapsed" if start>=due else "predicted_native_prefill_misses_deadline")
        else:
            accepted+=1
            result=generate(model,family,row,inputs[str(rid)][family],row["output_budget"],absolute=True)
            deliveries=result.pop("cpu_delivery_ns")
            stops=result["eos"] if isinstance(result["eos"],list) else [result["eos"]]
            if len(result["words"])!=row["output_budget"] and result["words"][-1] not in stops:
                raise ValueError("admitted request ended before its natural stop or output budget")
            on_time=deliveries[0]<=due and (not result["itl_ns"] or (
                limit["itl_ns"] is not None and max(result["itl_ns"])<=limit["itl_ns"]))
            successes+=int(on_time)
            emit(kind="served",quarter=quarter,start_ns=start-epoch,external_ns=ready[rid]-epoch,
                 deliveries_ns=[v-epoch for v in deliveries],service_ttft_ns=deliveries[0]-ready[rid],
                 ttft_due_ns=due-epoch,itl_limit_ns=limit["itl_ns"],slo_pass=on_time,**result)
        finished+=1
    stream.thread.join()
    span=ready[rows[-1]["row"]]-epoch
    emit(kind="window",quarter=quarter,time_scale=scale,arrivals=len(rows),admitted=accepted,
         fully_on_time=successes,offered_span_ns=span,drain_from_first_ns=perf_counter_ns()-epoch,
         goodput_req_s=successes*1e9/span)


@torch.inference_mode()
def main(args):
    import torch_musa

    manifest_raw=args.manifest.read_bytes()
    manifest=json.loads(manifest_raw)
    raw=args.tokens.read_bytes()
    bounds=json.loads(args.bounds.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=manifest["token_cache_sha256"] or (
            hashlib.sha256(manifest_raw).hexdigest()!=bounds["manifest_sha256"]):
        raise ValueError("workload differs from the timed native calibration")
    indices=json.loads(raw)
    panels=[p for p in bounds["panels"] if p["model"]==args.family]
    if len(panels)!=1:
        raise ValueError("missing or duplicate native deadline table")
    table={(r["depth"],r["upper"],r["slo"]):r for r in panels[0]["deadline_table"]}
    rule=None
    if args.admission:
        learned=json.loads(args.admission.read_bytes())
        if (learned["model"]!=args.family or learned["manifest_sha256"]!=bounds["manifest_sha256"]
                or learned["bounds_sha256"]!=hashlib.sha256(args.bounds.read_bytes()).hexdigest()):
            raise ValueError("ordinary admission was calibrated with different inputs")
        rule=learned["selected"]
    for row in manifest["requests"]:
        if row["quarter"] in args.quarters:
            length=row["models"][args.family]["tokens"]
            edge=next(e for e in (512,1024,2048,4096) if length<=e)
            limit=table.get((row[args.family+"_depth"],edge,row["slo"]))
            if (limit is None or limit["itl_ns"] is None) and not args.decline_unpriced:
                raise ValueError(f"Azure row {row['row']} has no measured full-request SLO")
    model=load_native(args.family,args.model_dir)
    with args.output.open("x",buffering=1) as out:
        def emit(**record):
            out.write(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup",model=args.family,quarters=args.quarters,time_scale=args.scale,
             decline_unpriced=args.decline_unpriced,admission=rule,
             policy="nonpreemptive single native request; choose among arrivals, reject predicted late prefills, "
                    "finish every admitted sequence",
             manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
             bounds_sha256=hashlib.sha256(args.bounds.read_bytes()).hexdigest(),
             device=torch.musa.get_device_name(0),torch=str(torch.__version__),torch_musa=str(torch_musa.__version__))
        warm=next(r for r in manifest["requests"] if r["split"]=="development")
        emit(kind="warmup",**generate(model,args.family,warm,indices[str(warm["row"])][args.family][:64],2))
        for quarter in args.quarters:
            rows=[r for r in manifest["requests"] if r["quarter"]==quarter]
            if len(rows)!=48 or rows!=sorted(rows,key=lambda r:(r["arrival_100ns"],r["row"])):
                raise ValueError("unexpected traced arrival order")
            for r in rows:
                if token_sha(indices[str(r["row"])][args.family])!=r["models"][args.family]["sha256"]:
                    raise ValueError(f"wrong tokens at Azure row {r['row']}")
            replay(model,args.family,rows,indices,table,args.scale,emit,args.decline_unpriced,rule)
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("family",choices=("ouro","huginn"))
    for field in ("model_dir","manifest","tokens","bounds","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--quarters",type=int,nargs="+",required=True)
    p.add_argument("--scale",type=int,choices=(1,20),default=1)
    p.add_argument("--decline-unpriced",action="store_true")
    p.add_argument("--admission",type=Path)
    main(p.parse_args())
