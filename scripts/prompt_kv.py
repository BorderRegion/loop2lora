"""Intervene on missing keys and values from a two-pass prompt while continuing four-pass decoding."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

import request_budget
from cache_layout import PaddedFull
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import score
from layer_history import REV, digest
from natural_decode import run_arm
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


ARMS = {
    "native": ((0,1,2,3),(0,1,2,3)),
    "two": ((0,1,1,1),(0,1,1,1)),
    "true_keys": ((0,1,2,3),(0,1,1,1)),
    "true_values": ((0,1,1,1),(0,1,2,3)),
    "three": ((0,1,2,2),(0,1,2,2)),
}


def change_prefix(bank, true_late, arm):
    mapping = ARMS[arm]
    end = bank.prefix-1
    for slot in range(48,96):
        depth, layer = divmod(slot,24)
        for component in range(2):
            donor = mapping[component][depth]
            donor_slot = donor*24+layer
            if donor < 2:
                source = bank.buffers[donor_slot][component][:,:,:end]
            else:
                source = true_late[donor_slot-48][component]
            bank.buffers[slot][component][:,:,:end].copy_(source)


def reader_for(bank, model, device):
    directory = BlockMeans(SimpleNamespace(prefix=bank.prefix,buffers=bank.buffers[:24]),keys_only=True)
    return SharedReader("shared4096",directory,None,bank.capacity,model.config.num_attention_heads,device)


def last_prompt(model, source, bank, ids):
    pos = bank.prefix-1
    bank.pos = pos
    reader = PaddedFull()
    reader.begin(pos)
    at = torch.tensor([pos], device=ids.device)
    with patch.object(source,"eager_attention_forward",reader):
        logits = decode(model,bank,ids[pos:pos+1][None],at,4)
    if reader.count != 96:
        raise ValueError("incomplete last prompt word")
    return logits.float().log_softmax(-1).cpu()


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    run = read(args.reference)
    docs = {r["name"]:r for r in run if r["kind"]=="document"}
    saved = {}
    if args.recovery:
        initial = [json.loads(line) for line in args.recovery.read_text().splitlines()]
        saved = {r["j"]:r for r in initial if r["kind"]=="token" and r["i"]==0 and r["arm"]=="native"}
        if initial[0]["revision"]!=REV or len(saved)!=64 or any(r.get("arm","native")!="native" for r in initial):
            raise ValueError("unmatched interrupted run")
    if run[0]["revision"] != REV:
        raise ValueError("different model")
    prefix = run[0]["prefix"]
    model, tok, source = load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,arms=ARMS)
        if args.recovery:
            write(kind="recovery",first_book_allowance_s=40,total_allowance_s=45,
                  cause="extra full-size device planes exhausted memory after first native control")
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            old = docs[name]
            if digest(cpu)!=old["token_sha256"] or offset!=old["char_offset"]:
                raise ValueError("different book")
            ids = cpu.to(args.device)
            original, logits = request_budget.prefill(model,source,ids[:prefix],len(ids),"musa_flash",1)
            fused = logits[0].float().log_softmax(-1).cpu()
            probe_ids = ids[:prefix+3].clone()
            probe_ids[prefix:prefix+2] = ids.new_tensor(old["output"][:2])
            check,_ = run_arm(model,source,original,probe_ids,prefix,"shared4096",args.device,
                              reader_for(original,model,args.device))
            if [int(fused.argmax()), *check.argmax(-1).tolist()]!=old["output"][:3]:
                raise ValueError("ordinary greedy target changed")
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),checked_greedy=old["output"][:3])
            order = list(ARMS) if i==0 else ["native",*reversed(list(ARMS)[1:])]
            # Only earlier prompt K/V are substituted. All depth-specific current and
            # future writes stay in a single set of device buffers.
            true_late = [[v[:,:,:prefix-1].cpu() for v in pair] for pair in original.buffers[48:]]
            for arm in order:
                if arm!="native":
                    change_prefix(original,true_late,arm)
                first = last_prompt(model,source,original,ids)
                reader = reader_for(original,model,args.device)
                suffix,_ = run_arm(model,source,original,ids,prefix,"shared4096",args.device,reader)
                outputs = torch.cat((first[None],suffix))
                if arm == "native":
                    teacher = outputs
                    native_kl = score(first,fused,int(cpu[prefix]))["kl"]
                    write(kind="first_check",i=i,kl=native_kl,top=int(first.argmax()),fused_top=int(fused.argmax()))
                    if native_kl > .005:
                        raise ValueError("full last word does not reproduce fused prefill")
                scores = []
                for j, lp in enumerate(outputs):
                    label = int(cpu[prefix+j])
                    values = score(lp,teacher[j],label)
                    if saved and i==0 and arm=="native":
                        prior=saved[j]
                        if label!=prior["label"] or values["top"]!=prior["top"] or abs(values["nll"]-prior["nll"])>1e-5:
                            raise ValueError("interrupted native control changed")
                    write(kind="token",i=i,j=j,arm=arm,label=label,**values)
                    scores.append(values["kl"])
                print(i,arm,round(sum(scores[1:])/63,5),round(perf_counter()-tick,1),flush=True)
                del reader
            seconds = perf_counter()-tick + (40 if args.recovery and i==0 else 0)
            write(kind="document_complete",i=i,seconds=seconds)
            del original,true_late
            torch.musa.empty_cache()
            if i==0 and seconds>80:
                write(kind="gate",reason="first book exceeded 80 seconds")
                break
        write(kind="complete",seconds=perf_counter()-start + (45 if args.recovery else 0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--recovery",type=Path)
    main(p.parse_args())
