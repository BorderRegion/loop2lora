"""Measure whole-core depth against two paid FFN visits at the same sparse attention width."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import torch

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from current_blocks import BlockMeans
from huginn_runtime import sync
from layer_history import REV,digest
from natural_decode import prefill,run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from real_read_sites import save_quality


class TwoFFNs:
    def __init__(self,model,reader,arm):
        self.layers = [l.mlp for l in model.model.layers]
        self.reader,self.arm = reader,arm
        self.cache = {}
        self.completed = 0

    def install(self,stack):
        for i,m in enumerate(self.layers):
            stack.enter_context(patch.object(m,"forward",partial(self.forward,i,m.forward)))

    def forward(self,i,native,x):
        visit,layer = divmod(self.reader.count-1,len(self.layers))
        if layer!=i or visit not in range(4):
            raise ValueError("unexpected FFN location")
        if visit==0 and i==0:
            self.paid,self.seen = 0,0
        self.seen += 1
        if visit in (0,3):
            value = native(x)
            self.paid += 1
            if visit==0 and self.arm=="hold_middle":
                self.cache[i] = value
        elif self.arm=="hold_middle":
            value = self.cache[i]
        else:
            value = torch.zeros_like(x)
        if visit==3 and i==len(self.layers)-1:
            if (self.seen,self.paid)!=(96,48):
                raise ValueError("wrong number of evaluated FFNs")
            self.completed += 1
        return value


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    raw = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if raw[0]["revision"]!=REV or raw[-1]["kind"]!="complete":
        raise ValueError("invalid dense reference")
    expected = {(r["i"],r["j"],r["arm"]):r for r in raw if r["kind"]=="token"}
    docs = {r["name"]:r for r in raw if r["kind"]=="document"}
    prefix = raw[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    interventions = ["zero_middle","hold_middle"]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,warmup=7,remote_tokens=4096)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("changed natural prompt")
            if not (args.snapshots/f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
                raise FileNotFoundError("required existing prefix")
            ids = cpu.to(args.device)
            bank = prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width = True
            means = BlockMeans(bank,keys_only=True)
            sync(args.device)
            arms = ["full4","shared3","shared2",*interventions]
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),arms=arms,
                  setup_seconds=perf_counter()-tick)
            quality = {}
            for arm in arms:
                depth = {"shared3":3,"shared2":2}.get(arm,4)
                reader = (PaddedFull() if arm=="full4" else
                          SharedReader("shared4096",means,None,len(ids),model.config.num_attention_heads,args.device))
                intervention = TwoFFNs(model,reader,arm) if arm in interventions else None
                with ExitStack() as stack:
                    if intervention:
                        intervention.install(stack)
                    lp,times = run_arm(model,source,bank,ids,prefix,arm,args.device,reader,depth_override=depth)
                if intervention and intervention.completed!=len(times):
                    raise ValueError("incomplete FFN trace")
                if arm=="full4":
                    teacher = lp
                rows = []
                def record(**row):
                    rows.append(row)
                    write(**row)
                save_quality(record,arm,i,lp,times,teacher,cpu[prefix+1:],expected)
                quality[arm] = dict(kl=mean(r["kl"] for r in rows),nll=mean(r["nll"] for r in rows),
                                    median_ms=median(times[7:]))
                write(kind="arm_complete",arm=arm,i=i,depth=depth,ffns=48 if intervention else 24*depth,
                      steps=len(rows),**quality[arm])
                print("measured",i,arm,round(perf_counter()-tick,1),flush=True)
            if i==0:
                native3_kl = mean(expected[i,j,"full3"]["kl"] for j in range(len(times)))
                base = quality["shared3"]
                interventions = [a for a in interventions if quality[a]["kl"]<=.8*min(base["kl"],native3_kl)
                                 and quality[a]["median_ms"]<=1.05*base["median_ms"]
                                 and quality[a]["nll"]<=base["nll"]+.02]
                write(kind="decision",native3_kl=native3_kl,second_book_interventions=interventions)
            del bank,means,teacher,lp,reader,intervention
            if args.device=="musa":
                torch.musa.empty_cache()
            elapsed = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            if i==0 and elapsed>80:
                write(kind="resource_gate",reason="first book exceeded 80 seconds")
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
