"""Give selected prompt rows true paired deep KV and measure later real-token predictions."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import request_budget
from core_depth_report import read
from layer_history import REV,digest
from natural_decode import run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt,reader_for
from recurrent_prefill import quality
from request_budget import fused


VISIBLE=("recent","stride","prompt")


class PromptSalience:
    def __init__(self,n,device):
        self.blocks=torch.zeros(n//8,device=device)
        self.visits=0

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        if self.visits<24:
            far=k[:,:,16:-256]
            probabilities=((q[:,:,-16:]@far.transpose(-1,-2))*scaling).float().softmax(-1)
            self.blocks[2:-32]+=probabilities.unflatten(-1,(-1,8)).sum((0,1,2,4))
        self.visits+=1
        return fused(module,q,k,v,mask,scaling,**kwargs)


class TeacherSalience:
    def __init__(self,reader,n,device):
        self.reader=reader
        self.blocks=torch.zeros(n//8,device=device)

    @property
    def count(self):
        return self.reader.count

    def begin(self,pos):
        self.reader.begin(pos)

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        slot=self.count
        out=self.reader(module,q,k,v,mask,scaling,**kwargs)
        if slot>=24:
            ids=self.reader.selected[module.layer_idx]
            kk=k[0,self.reader.heads,ids]
            scores=((q@kk[None].transpose(-1,-2))*scaling)[0,:,0].float()
            blocks=ids//8
            eligible=(blocks>=2)&(blocks<len(self.blocks)-32)
            p=scores.masked_fill(~eligible,-torch.inf).softmax(-1)
            self.blocks.scatter_add_(0,blocks.clamp_max(len(self.blocks)-1).flatten(),p.flatten())
        return out


def select(name,fraction,signals):
    n=len(signals["prompt"])
    eligible=torch.arange(2,n-32)
    k=n//fraction-34
    if name=="recent":
        inside=eligible[-k:]
    elif name=="stride":
        inside=eligible[((2*torch.arange(k)+1)*len(eligible))//(2*k)]
    else:
        inside=eligible[signals[name][eligible].argsort(descending=True,stable=True)[:k]]
    blocks=torch.cat((torch.arange(2),inside,torch.arange(n-32,n))).sort().values
    if len(blocks.unique())!=n//fraction:
        raise ValueError("wrong row budget")
    return blocks


def install(bank,exact,arm,blocks,device):
    end=bank.prefix-1
    if blocks is not None:
        mask=torch.zeros(bank.prefix//8,dtype=torch.bool,device=device)
        mask[blocks.to(device)]=True
        valid=mask.repeat_interleave(8)[:end][None,None,:,None]
    for layer in range(24):
        for c in range(2):
            base=bank.buffers[layer][c][:,:,:end]
            second,third,fourth=[bank.buffers[d*24+layer][c][:,:,:end] for d in (1,2,3)]
            if arm=="three":
                fourth.copy_(third)
            elif arm=="two":
                third.copy_(second)
                fourth.copy_(second)
            elif arm=="one":
                for dest in (second,third,fourth):
                    dest.copy_(base)
            else:
                for d,dest in enumerate((second,third)):
                    truth=exact[d*24+layer][c].to(device)
                    torch.where(valid,truth,base,out=dest)
                fourth.copy_(third)


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    ref=read(args.reference)
    if ref[0]["revision"]!=REV:
        raise ValueError("different model")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    prefix=ref[0]["prefix"]
    model,tok,source=load_ouro(args.ouro,args.device)
    winner=None
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            doc=docs[name]
            if digest(cpu)!=doc["token_sha256"] or offset!=doc["char_offset"] or cpu[prefix:].tolist()!=doc["labels"]:
                raise ValueError("different input")
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"])
            ids=cpu.to(args.device)
            prompt=PromptSalience(prefix,args.device)
            with patch.object(request_budget,"fused",prompt):
                bank,dense=request_budget.prefill(model,source,ids[:prefix],len(ids),"musa_flash",1)
            if prompt.visits!=96 or abs(float(prompt.blocks.sum())-24*16*16)>1:
                raise ValueError("incomplete prompt salience")
            dense=dense[0].float().log_softmax(-1).cpu()
            reader=reader_for(bank,model,args.device) if args.directory_before_replay else None
            first=last_prompt(model,source,bank,ids)
            if reader is None:
                reader=reader_for(bank,model,args.device)
            seen=TeacherSalience(reader,prefix,args.device)
            suffix,_=run_arm(model,source,bank,ids,prefix,"shared4096",args.device,seen)
            teacher=torch.cat((first[None],suffix))
            if abs(float(seen.blocks.sum())/(63*72*16)-1)>.002:
                raise ValueError("incomplete future salience")
            first_kl=float((dense.exp()*(dense-first)).sum())
            if first_kl>.005:
                raise ValueError("fused teacher differs from dense last-word check")
            signals={s:x.cpu() for s,x in (("prompt",prompt.blocks),("future",seen.blocks))}
            write(kind="arm",i=i,arm="native",first_replay_kl=first_kl,**quality(teacher,teacher,cpu[prefix:]))
            exact=[[t[:,:,:prefix-1].cpu() for t in pair] for pair in bank.buffers[24:72]]
            qarms=list(VISIBLE) if i==0 else [winner]
            paths=["three","two",*(["one"] if i==0 else []),*(s+"_4" for s in (*qarms,"future"))]
            metrics={}
            for arm in paths:
                blocks=None
                if "_" in arm:
                    policy,frac=arm.rsplit("_",1)
                    blocks=select(policy,int(frac),signals)
                    weight={k:float(v[blocks].sum()/v.sum()) for k,v in signals.items()}
                    write(kind="selection",i=i,arm=arm,blocks=blocks.tolist(),coverage=weight)
                install(bank,exact,arm,blocks,args.device)
                first=last_prompt(model,source,bank,ids)
                suffix,_=run_arm(model,source,bank,ids,prefix,"shared4096",args.device,reader)
                outputs=torch.cat((first[None],suffix))
                measures=quality(outputs,teacher,cpu[prefix:])
                metrics[arm]=measures["kl"]
                write(kind="arm",i=i,arm=arm,**measures)
                print(i,arm,round(measures["kl"],5),round(perf_counter()-tick,1),flush=True)
                if arm=="future_4":
                    if i==0:
                        winner=min(VISIBLE,key=lambda a:metrics[a+"_4"])
                    paths.append(winner+"_2")
            elapsed=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed,winner=winner)
            del bank,exact,reader,seen
            torch.musa.empty_cache()
            if i==0 and elapsed>145:
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--directory-before-replay",action="store_true",
                   help="Reproduce the original diagnostic's directory before the last prompt word was refreshed.")
    main(p.parse_args())
