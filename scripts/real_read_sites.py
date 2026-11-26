"""Compare where to spend the same number of global history visits against simple wider working sets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from cache_layout import PaddedFull
from layer_history import REV, digest
from natural_decode import SparseDecode, prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


def schedule(arm):
    band = {"first8":range(0,8),"middle8":range(8,16),"last8":range(16,24)}.get(arm,())
    schedule_rows = []
    for depth in range(1,5):
        for layer in range(24):
            full = depth==1 or layer in band or (depth==2 and arm in ("second_stale","second_fresh"))
            choose = depth==(2 if arm=="second_fresh" else 1) and layer not in band and arm!="recent4096"
            schedule_rows.append("select" if choose else "complete" if full else "sparse")
    return schedule_rows


class ScheduledReader(SparseDecode):
    def __init__(self,native,arm,capacity,heads,device):
        width = {"wide2048":2048,"wide4096":4096,"recent4096":4096}.get(arm,512)
        mode = "recent4" if arm=="recent4096" else "selected4"
        super().__init__(native,mode,capacity,heads,device,padded=True,remote_tokens=width)
        self.plan = schedule(arm)

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        action = self.plan[self.count]
        if action=="sparse":
            return super().__call__(module,q,k,v,mask,scaling,dropout,**kwargs)
        if mask is not None or dropout or module.layer_idx!=self.count%24 or k.shape[2]<self.end:
            raise ValueError("invalid global read")
        self.count += 1
        scores = (q @ k.transpose(-1,-2))*scaling
        scores[...,self.end:].fill_(-torch.inf)
        probability = scores.float().softmax(-1)
        if action=="select":
            self.remember(module.layer_idx,probability)
        return (probability.to(v.dtype) @ v).transpose(1,2).contiguous(),None


REFERENCE = {"full4":"full4","full3":"full3","selected512":"selected4"}
CANDIDATES = ("selected512","first8","wide2048","middle8","second_stale",
              "recent4096","last8","second_fresh","wide4096","full3")


def save_quality(write,arm,book,lp,times,teacher,labels,reference):
    kl = (teacher.exp()*(teacher-lp)).sum(-1)
    nll = -lp[torch.arange(len(labels)),labels]
    top = lp.argmax(-1)
    if not (kl.isfinite().all() and nll.isfinite().all()):
        raise ValueError("nonfinite prediction")
    for j,ms in enumerate(times):
        record = dict(kind="token",i=book,j=j,arm=arm,label=int(labels[j]),top=int(top[j]),
                      kl=float(kl[j]),nll=float(nll[j]),ms=ms)
        if arm in REFERENCE:
            check = reference[book,j,REFERENCE[arm]]
            if any(check[k]!=record[k] for k in ("top","label")) or max(
                    abs(check[k]-record[k]) for k in ("kl","nll"))>.0001:
                raise ValueError(f"prior reference changed for {book} {j} {arm}")
        write(**record)


@torch.inference_mode()
def main(args):
    begin = perf_counter()
    torch.set_num_threads(8)
    raw = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if raw[-1]["kind"]!="complete" or raw[0]["revision"]!=REV:
        raise ValueError("incomplete prior experiment")
    ref = {(r["i"],r["j"],r["arm"]):r for r in raw if r["kind"]=="token"}
    docs = {r["name"]:r for r in raw if r["kind"]=="document"}
    prefix = raw[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,warmup=7,
              arms=["full4",*CANDIDATES],schedules={a:schedule(a) for a in CANDIDATES if a!="full3"},
              observations=63)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("natural text changed")
            ids = cpu.to(args.device)
            bank = prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width = True
            arms = ["full4",*(CANDIDATES[::-1] if i else CANDIDATES)]
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,
                  prefill_seconds=perf_counter()-tick,arms=arms)
            for arm in arms:
                reader = (PaddedFull() if arm in ("full4","full3") else
                          ScheduledReader(source.eager_attention_forward,arm,len(ids),model.config.num_attention_heads,args.device))
                lp,times = run_arm(model,source,bank,ids,prefix,arm,args.device,reader)
                if arm=="full4":
                    teacher = lp
                save_quality(write,arm,i,lp,times,teacher,cpu[prefix+1:],ref)
                print("measured",i,arm,round(perf_counter()-tick,1),flush=True)
            del bank
            if args.device=="musa":
                torch.musa.empty_cache()
            seconds = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=seconds)
            if i==0 and seconds>210:
                write(kind="resource_gate",second_document=False)
                break
        write(kind="complete",seconds=perf_counter()-begin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
