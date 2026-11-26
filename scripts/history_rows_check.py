"""Rebuild the first-loop block directory after the dense final prompt update."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from core_depth_report import read
from history_rows import install
from layer_history import REV,digest
from natural_decode import run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt,reader_for
from recurrent_prefill import quality
from request_budget import prefill


@torch.inference_mode()
def main(args):
    tick=perf_counter()
    torch.set_num_threads(8)
    raw=read(args.raw)
    control=read(args.control)
    n=raw[0]["prefix"]
    if raw[0]["revision"]!=REV or control[0]["revision"]!=REV:
        raise ValueError("model revision changed")
    model,tok,source=load_ouro(args.ouro,args.device)
    name,off,cpu=next(source_ids(args,tok))
    original=next(r for r in raw if r["kind"]=="document")
    if (name,off,digest(cpu))!=(original["name"],original["char_offset"],original["token_sha256"]):
        raise ValueError("different input")
    winner=next(r["winner"] for r in raw if r["kind"]=="document_complete")+"_4"
    indices=next(r["blocks"] for r in raw if r["kind"]=="selection" and r["i"]==0 and r["arm"]==winner)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,name=name,token_sha256=digest(cpu),initial_s=raw[-1]["seconds"],winner=winner)
        ids=cpu.to(args.device)
        bank,_=prefill(model,source,ids[:n],len(ids),"musa_flash",1)
        before=reader_for(bank,model,args.device)
        first=last_prompt(model,source,bank,ids)
        correct=reader_for(bank,model,args.device)
        changed=[]
        for (old,_),(new,_) in zip(before.means.buffers,correct.means.buffers,strict=True):
            changed.append((old!=new).any(-1).any(1)[0].nonzero().flatten().tolist())
        if any(set(block)-{n//8-1} for block in changed):
            raise ValueError("more than the replayed block changed")
        write(kind="directory",changed_blocks_by_layer=changed)
        del before
        valid=torch.zeros(n//8,device=args.device,dtype=torch.bool)
        valid[indices]=True
        valid=valid.repeat_interleave(8)[:n-1][None,None,:,None]
        enough=245-raw[-1]["seconds"]-(perf_counter()-tick)>26.5
        for arm in ["native",*(["three"] if enough else []),winner]:
            if arm=="three":
                install(bank,None,arm,None,args.device)
            elif arm==winner:
                for l in range(24):
                    for c in range(2):
                        base=bank.buffers[l][c][:,:,:n-1]
                        for d in (1,2):
                            current=bank.buffers[d*24+l][c][:,:,:n-1]
                            torch.where(valid,current,base,out=current)
                        bank.buffers[72+l][c][:,:,:n-1].copy_(bank.buffers[48+l][c][:,:,:n-1])
            if arm!="native":
                first=last_prompt(model,source,bank,ids)
            suffix,_=run_arm(model,source,bank,ids,n,"shared4096",args.device,correct)
            output=torch.cat((first[None],suffix))
            if arm=="native":
                teacher=output
            result=quality(output,teacher,cpu[n:])
            write(kind="arm",i=0,arm=arm,**result)
            print(arm,round(result["kl"],5),round(perf_counter()-tick,2),flush=True)
        write(kind="complete",seconds=perf_counter()-tick)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","raw","control","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
