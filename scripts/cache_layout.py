"""Compare valid-prefix and fully padded attention on identical real cache contents."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from huginn_runtime import sync
from layer_history import REV, digest
from natural_decode import SparseDecode, prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


class PaddedFull:
    def begin(self,pos):
        self.end = pos+1
        self.count = 0

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        if mask is not None or dropout or module.layer_idx != self.count%24:
            raise ValueError("unexpected full reader")
        self.count += 1
        scores = (q @ k.transpose(-1,-2))*scaling
        scores[...,self.end:].fill_(-torch.inf)
        prob = scores.float().softmax(-1).to(v.dtype)
        return (prob @ v).transpose(1,2).contiguous(), None


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    ref = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if ref[-1]["kind"] != "complete" or ref[0]["revision"] != REV:
        raise ValueError("E037 reference is incomplete")
    old = {(r["arm"],r["j"]):r for r in ref if r["kind"]=="token" and r["i"]==0}
    document = next(r for r in ref if r["kind"]=="document" and r["i"]==0)
    prefix = ref[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    name,offset,cpu = next(source_ids(args,tok))
    if name != document["name"] or digest(cpu) != document["token_sha256"] or offset != document["char_offset"]:
        raise ValueError("natural book changed")
    ids = cpu.to(args.device)
    arms = (("selected4","padded"),("full4","slice"),("full3","padded"),
            ("full3","slice"),("full4","padded"),("selected4","slice"))
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),name=name,token_sha256=digest(cpu),
              prefix=prefix,capacity=len(ids),positions=32,warmup=7,arms=arms)
        bank = prefill(model,source,ids[:prefix],len(ids),args.device)
        sync(args.device)
        write(kind="prefill",seconds=perf_counter()-start)
        arms_data = {}
        for arm,layout in arms:
            bank.fixed_width = layout=="padded"
            reader = None
            if bank.fixed_width:
                reader = (SparseDecode(source.eager_attention_forward,arm,len(ids),model.config.num_attention_heads,
                                       args.device,padded=True) if arm=="selected4" else PaddedFull())
            lp,times = run_arm(model,source,bank,ids[:prefix+33],prefix,arm,args.device,reader)
            arms_data[arm,layout] = lp
            for j,ms in enumerate(times):
                write(kind="token",arm=arm,layout=layout,j=j,ms=ms)
            print("timed",arm,layout,flush=True)
        teacher = arms_data["full4","slice"]
        for (arm,layout),lp in arms_data.items():
            same = arms_data[arm,"slice"]
            kl_same = (same.exp()*(same-lp)).sum(-1)
            kl_teacher = (teacher.exp()*(teacher-lp)).sum(-1)
            labs = cpu[prefix+1:prefix+33]
            nll = -lp[torch.arange(len(labs)),labs]
            if not (nll.isfinite().all() and kl_same.isfinite().all() and kl_teacher.isfinite().all()):
                raise ValueError("nonfinite comparison")
            for j in range(len(labs)):
                write(kind="quality",arm=arm,layout=layout,j=j,kl_layout=float(kl_same[j]),
                      kl_teacher=float(kl_teacher[j]),top=int(lp[j].argmax()),same_top=int(same[j].argmax()),
                      nll=float(nll[j]),label=int(labs[j]))
                if layout=="slice":
                    e = old[arm,j]
                    if (int(labs[j])!=e["label"] or abs(float(nll[j])-e["nll"])>.0001
                            or abs(float(kl_teacher[j])-e["kl"])>.0001 or int(lp[j].argmax())!=e["top"]):
                        raise ValueError("original E037 quality changed")
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
