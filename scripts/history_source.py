"""Separate dense/sparse attention from self-written/teacher historical KV at the same 32K contexts."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import torch

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import match, pass_once, score
from huginn_runtime import sync
from layer_history import REV, digest
from natural_decode import prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


def run_positions(model, source, bank, reader, ids, order, depths, device):
    position_ids = torch.arange(len(ids), device=device)
    results = {}
    with patch.object(source, "eager_attention_forward", reader):
        for pos in order:
            at = position_ids[pos:pos+1]
            bank.pos = pos
            sync(device)
            tick = perf_counter()
            reader.begin(pos)
            h = model.model.embed_tokens(ids[pos:pos+1][None])
            rotary = model.model.rotary_emb(h, at[None])
            for depth in depths:
                h = pass_once(model,h,bank,at,rotary,depth)
            logits = model.lm_head(h)[0,0]
            sync(device)
            ms = 1000*(perf_counter()-tick)
            if reader.count != 24*len(depths):
                raise ValueError("incorrect real depth")
            results[pos] = (logits.float().log_softmax(-1).cpu(), ms)
    return results


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    reference, cuts = read(args.reference), read(args.cuts)
    if reference[0]["revision"] != REV or cuts[0]["revision"] != REV:
        raise ValueError("different model")
    target = {(r["i"],r["j"]):r for r in reference if r["kind"]=="token" and r["arm"]=="full4"}
    previous = {(r["i"],r["j"]):r for r in cuts if r["kind"]=="token" and r["p"]==0}
    doc_data = {r["name"]:r for r in cuts if r["kind"]=="document"}
    prefix = reference[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    arms = ("wide_own","full_teacher","wide_teacher","full_own")
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,warmup=7,arms=arms)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            expected = doc_data[name]
            if digest(cpu)!=expected["token_sha256"] or offset!=expected["char_offset"]:
                raise ValueError("different text")
            if not (args.snapshots/f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
                raise FileNotFoundError("missing original prefix")
            ids = cpu.to(args.device)
            bank = prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width = True
            teacher,_ = run_arm(model,source,bank,ids,prefix,"full4",args.device,PaddedFull())
            saved = [[v[:,:,prefix:].clone() for v in pair] for pair in bank.buffers]
            order = list(range(prefix,len(ids)-1))
            for j,t in enumerate(teacher):
                match(score(t,t,int(cpu[prefix+j+1])),target[i,j])
            probe = run_positions(model,source,bank,PaddedFull(),ids,[order[-1],order[0]],(0,1,2,3),args.device)
            for pos,(lp,_) in probe.items():
                match(score(lp,teacher[pos-prefix],int(cpu[pos+1])),target[i,pos-prefix])
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,
                  reverse_full_checked=[order[-1],order[0]])
            means = BlockMeans(bank,keys_only=True)
            for arm in (arms if i==0 else tuple(reversed(arms))):
                for current,suffix in zip(bank.buffers,saved,strict=True):
                    for buf,original in zip(current,suffix,strict=True):
                        buf[:,:,prefix:].copy_(original)
                historical = arm.endswith("teacher")
                if arm.startswith("wide"):
                    # First-pass ranking in reverse order must already see every complete teacher suffix block.
                    if historical:
                        end = order[-1]//8*8
                        for layer in range(24):
                            means.fill(means.buffers[layer][0],bank.buffers[layer][0],prefix,end)
                    reader = SharedReader("shared4096",means,None,len(ids),model.config.num_attention_heads,args.device)
                else:
                    reader = PaddedFull()
                sequence = list(reversed(order)) if historical else order
                measured = run_positions(model,source,bank,reader,ids,sequence,(0,2,3),args.device)
                stats = []
                for j,pos in enumerate(order):
                    lp,ms = measured[pos]
                    label = int(cpu[pos+1])
                    values = score(lp,teacher[j],label)
                    if arm=="wide_own":
                        match(values,previous[i,j])
                    write(kind="token",i=i,j=j,arm=arm,label=label,ms=ms,**values)
                    stats.append(values)
                summary = dict(kl=mean(r["kl"] for r in stats),nll=mean(r["nll"] for r in stats),
                               median_ms=median(measured[pos][1] for pos in sequence[7:]))
                write(kind="arm_complete",i=i,arm=arm,**summary)
                print(i,arm,round(summary["kl"],5),round(perf_counter()-tick,1),flush=True)
            elapsed = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            del saved, means, bank, reader, current, suffix, buf, original
            if args.device=="musa":
                torch.musa.empty_cache()
            if i==0 and elapsed>85:
                write(kind="gate",reason="first book exceeded 85 seconds")
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","cuts","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
