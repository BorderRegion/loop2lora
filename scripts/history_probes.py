"""Hold the first-pass state fixed while varying the depth of the historical KV read."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from huginn_runtime import sync
from layer_history import REV, digest
from natural_decode import prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


NAMES = ("first","second","third_history","fourth_history")


def pass_once(model,h,bank,position,rotary,depth,switch_at=None):
    for index,layer in enumerate(model.model.layers):
        if index==switch_at:
            depth+=1
        h = layer(h,attention_mask=None,position_ids=position[None],past_key_value=bank,
                  cache_position=position,position_embeddings=rotary,current_ut=depth)
    return model.model.norm(h)


def paths(model,source,bank,reader,ids,pos,position,serial=False,same_history=False):
    h = model.model.embed_tokens(ids[pos:pos+1][None])
    rotary = model.model.rotary_emb(h,position[None])
    bank.pos = pos
    reader.begin(pos)
    with patch.object(source,"eager_attention_forward",reader):
        first = pass_once(model,h,bank,position,rotary,0)
        states = [first]
        for depth in (1,2,3):
            start = states[-1] if serial else first
            states.append(pass_once(model,start,bank,position,rotary,1 if same_history else depth))
    if reader.count!=96:
        raise ValueError("incomplete four-path capture")
    return torch.stack([model.lm_head(s)[0,0].float().cpu() for s in states])


def score(logp,teacher,label):
    return dict(top=int(logp.argmax()),nll=-logp[label].item(),kl=(teacher.exp()*(teacher-logp)).sum().item())


def match(actual,prior):
    if actual["top"]!=prior["top"] or max(abs(actual[key]-prior[key]) for key in ("nll","kl"))>.0001:
        raise ValueError(f"failed to reproduce controls: {actual} vs {prior}")


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    control,wide = read(args.reference),read(args.wide)
    if control[0]["revision"]!=REV or wide[0]["revision"]!=REV:
        raise ValueError("incorrect frozen model")
    expected = {(r["i"],r["j"],r["arm"]):r for r in control if r["kind"]=="token"}
    wide_first = {r["i"]:r for r in wide if r["kind"]=="token" and r["j"]==0 and r["arm"]=="shared4096"}
    docs={r["name"]:r for r in control if r["kind"]=="document"}
    prefix=control[0]["prefix"]
    old={}
    if args.first_attempt:
        prior=[json.loads(s) for s in args.first_attempt.read_text().splitlines()]
        if prior[0]["revision"]!=REV:
            raise ValueError("different first attempt")
        old={(r["i"],r["j"]):r["arms"] for r in prior if r["kind"]=="token"}
    model,tok,source=load_ouro(args.ouro,args.device)
    args.arrays.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,remote_tokens=4096,
              outputs=NAMES,head_logits="native BF16 bits stored as 16-bit integers",teacher="FP32 log probabilities")
        if old:
            write(kind="recovery",previous_tokens=len(old),total_seconds_charged=45,first_book_seconds_charged=38)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("changed source text")
            if not (args.snapshots/f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
                raise FileNotFoundError("required existing dense prefill")
            ids=cpu.to(args.device)
            bank=prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width=True
            teacher,_=run_arm(model,source,bank,ids,prefix,"full4",args.device,PaddedFull())
            means=BlockMeans(bank,keys_only=True)
            reader=SharedReader("shared4096",means,None,len(ids),model.config.num_attention_heads,args.device)
            positions=torch.arange(len(ids),device=args.device)
            logits=[]
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu))
            for j,pos in enumerate(range(prefix,len(ids)-1)):
                position=positions[pos:pos+1]
                label=int(cpu[pos+1])
                full=score(teacher[j],teacher[j],label)
                match(full,expected[i,j,"full4"])
                if j==0:
                    seq=paths(model,source,bank,reader,ids,pos,position,serial=True)
                    check=score(seq[-1].log_softmax(-1),teacher[j],label)
                    match(check,wide_first[i])
                    repeated=paths(model,source,bank,reader,ids,pos,position,same_history=True)
                    err=(repeated[1:]-repeated[1]).abs().max().item()
                    if err!=0:
                        raise ValueError("identical causal inputs produced different probes")
                    write(kind="check",i=i,serial_sparse4=check,same_history_max_logit_error=err)
                vals=paths(model,source,bank,reader,ids,pos,position)
                bits=vals.bfloat16().contiguous().view(torch.int16)
                if not vals.isfinite().all() or not torch.equal(bits.view(torch.bfloat16).float(),vals):
                    raise ValueError("nonfinite logits or unexpected native precision")
                logits.append(bits.numpy())
                metrics={arm:score(lp,teacher[j],label) for arm,lp in zip(NAMES,vals.log_softmax(-1))}
                match(metrics["second"],expected[i,j,"shared2"])
                if (i,j) in old and metrics!=old[i,j]:
                    raise ValueError("first-attempt token changed")
                write(kind="token",i=i,j=j,label=label,arms=metrics,teacher=full)
            dest=args.arrays/f"book-{i}.npz"
            with dest.open("xb") as f:
                np.savez(f,logits=np.stack(logits),teacher=teacher.numpy(),labels=cpu[prefix+1:].numpy())
            sync(args.device)
            elapsed=perf_counter()-tick+(38 if old and i==0 else 0)
            write(kind="document_complete",i=i,seconds=elapsed,array_file=dest.name,
                  array_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
            print("captured",name,len(logits),round(elapsed,2),flush=True)
            del bank,reader,means,teacher,logits
            if args.device=="musa":
                torch.musa.empty_cache()
            if i==0 and elapsed>78:
                write(kind="resource_gate",reason="first document exceeded 78 seconds")
                break
        write(kind="complete",seconds=perf_counter()-start+(45 if old else 0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","wide","snapshots","arrays","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--first-attempt",type=Path)
    main(p.parse_args())
