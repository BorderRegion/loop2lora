"""Identify real device time available to alternative recurrent prefill mechanisms."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import request_budget
from core_depth_report import read
from huginn_runtime import sync
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


def stamp():
    event = torch.musa.Event(enable_timing=True)
    event.record()
    return event


class Trace:
    def __init__(self):
        self.rows = []
        self.ends = []
        self.handles = []

    def install(self, model):
        def layer_start(layer, inputs):
            self.rows.append({"layer_start":stamp()})

        def mark(key):
            def record(module, *args):
                self.rows[-1][key] = stamp()
            return record

        for layer in model.model.layers:
            self.handles.append(layer.register_forward_pre_hook(layer_start))
            self.handles.append(layer.register_forward_hook(mark("layer_end")))
            for name, module in (("attention",layer.self_attn),("ffn",layer.mlp)):
                self.handles.append(module.register_forward_pre_hook(mark(name+"_start")))
                self.handles.append(module.register_forward_hook(mark(name+"_end")))
        def gate_end(module, inputs, output):
            self.ends.append(stamp())
        self.handles.append(model.model.early_exit_gate.register_forward_hook(gate_end))

    def remove(self):
        for handle in self.handles:
            handle.remove()

    def wrap(self, original):
        def call(*args, **kwargs):
            self.rows[-1]["aggregate_start"] = stamp()
            out = original(*args, **kwargs)
            self.rows[-1]["aggregate_end"] = stamp()
            return out
        return call

    def times(self):
        if len(self.rows) != 96 or len(self.ends) != 4:
            raise ValueError("missing timed recurrent work")
        layers = [{k:r[k+"_start"].elapsed_time(r[k+"_end"]) for k in ("layer","attention","aggregate","ffn")}
                  for r in self.rows]
        loops = [self.rows[24*i]["layer_start"].elapsed_time(end) for i,end in enumerate(self.ends)]
        return layers, loops


def forward(model, source, ids, capacity, device):
    sync(device)
    start = perf_counter()
    bank, logits = request_budget.prefill(model, source, ids, capacity, "musa_flash", 1)
    sync(device)
    seconds = perf_counter()-start
    del bank
    return logits[0].float().cpu(), seconds


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    ref = read(args.reference)
    if ref[0]["revision"] != REV or not all(r["backend"]=="musa_flash" for r in ref if r["kind"]=="document"):
        raise ValueError("unmatched strong prefill reference")
    docs = {r["name"]:r for r in ref if r["kind"]=="document"}
    model, tokenizer, source = load_ouro(args.ouro, args.device)
    prefix = ref[0]["prefix"]
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,prefix=prefix,torch=str(torch.__version__),device=torch.musa.get_device_name())
        for i,(name,offset,cpu) in enumerate(source_ids(args,tokenizer)):
            tick = perf_counter()
            previous = docs[name]
            if digest(cpu) != previous["token_sha256"] or offset != previous["char_offset"]:
                raise ValueError("different long prefix")
            ids = cpu.to(args.device)
            if i==0:
                forward(model,source,ids[:1024],1088,args.device)
                native, check_time = forward(model,source,ids[:prefix],len(ids),args.device)
            else:
                check_time = previous["prefill_s"]
            trace = Trace()
            trace.install(model)
            try:
                with patch.object(request_budget,"fused",trace.wrap(request_budget.fused)):
                    output, timed = forward(model,source,ids[:prefix],len(ids),args.device)
            finally:
                trace.remove()
            layers, loops = trace.times()
            top = int(output.argmax())
            error = float((output-native).abs().max()) if i==0 else None
            diff = abs(timed/check_time-1)
            intervals = all(0 < r["aggregate"] <= r["attention"] <= r["layer"]+.05
                            and 0 < r["ffn"] and r["attention"]+r["ffn"] < r["layer"]+.05 for r in layers)
            intervals = intervals and all(sum(r["layer"] for r in layers[24*j:24*(j+1)]) <= loops[j]+1 for j in range(4))
            valid = intervals and sum(loops) <= timed*1000+1 and top == previous["output"][0] and error in (None,0.) and diff <= .12
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),top=top,
                  max_control_logit_diff=error,control_s=check_time,timed_s=timed,valid=valid,
                  intervals=intervals,device_ms=layers,loop_ms=loops,seconds=perf_counter()-tick)
            print(name,round(check_time,3),round(timed,3),valid,flush=True)
            if not valid or (i==0 and perf_counter()-tick>55):
                write(kind="gate", reason="control or first book time")
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
