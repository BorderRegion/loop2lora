"""Hold suffix computation fixed and choose prompt KV recurrent depths independently."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step


class RecordPrompt:
    def __init__(self, prefix):
        self.prefix = prefix
        self.planes = {}

    def update(self, k, v, idx):
        self.planes[int(idx)] = (k[:, :, :self.prefix].clone(), v[:, :, :self.prefix].clone())
        return k, v


def depth_index(t, schedule, depth, full):
    if schedule == "first":
        return t
    if schedule == "late":
        return full-depth+t
    if schedule == "stride":
        return round(t*full/depth)
    raise ValueError(schedule)


class ReadPrompt:
    def __init__(self, recorded, key, value, depth, full):
        self.recorded, self.key, self.value = recorded, key, value
        self.depth, self.full = depth, full

    def indices(self, idx):
        if idx < 2:
            return idx, idx
        t, layer = divmod(idx-2, 4)
        return tuple(2 + 4*(depth_index(t+1, schedule, self.depth, self.full)-1) + layer
                     for schedule in (self.key, self.value))

    def update(self, k, v, idx):
        source = self.recorded.planes
        p = self.recorded.prefix
        ik, iv = self.indices(int(idx))
        return (torch.cat((source[ik][0], k[:,:,p:]), dim=2).contiguous(),
                torch.cat((source[iv][1], v[:,:,p:]), dim=2).contiguous())


def compute(model, e, h, freq, pos, rounds, cache=None):
    for t in range(1,rounds+1):
        h = step(model,h,e,freq,t,cache)
    logits = model.predict_from_latents(h,position_ids=pos,past_key_values=cache).logits
    return h, logits.log_softmax(-1)


@torch.inference_mode()
def main(args):
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    test = [v["i"] for v in panel if v.get("partition") == "evaluation"]
    model, _ = load_model(args.assets / "huginn", args.device)
    pos = torch.arange(panel[0]["length"], device=args.device)
    freq = model.freqs_cis.index_select(1,pos)
    names = ("first","late","stride")
    with args.output.open("x", buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup", prefix=args.prefix, depth=args.depth, teacher=16)
        for i in test:
            row = read_row(args.scratch,i)
            e = row["e"][None].to(args.device)
            h = initial(model,e,panel[0]["seed"]+i)
            rec = RecordPrompt(args.prefix)
            h16,teacher = compute(model,e,h,freq,pos,16,rec)
            if not torch.equal(h16[0].cpu(),row["h16"]):
                raise ValueError("capture changed teacher")
            native_h,native = compute(model,e,h,freq,pos,args.depth)
            if args.depth==8 and not torch.equal(native_h[0].cpu(),row["h8"]):
                raise ValueError("native shallow mismatch")
            labels = row["ids"][args.prefix+1:].to(args.device)
            write(kind="article",i=i,arm="native",
                  **metrics(native[:,args.prefix:],teacher[:,args.prefix:],labels))
            for k,v in itertools.product(names,repeat=2):
                cache=ReadPrompt(rec,k,v,args.depth,16)
                _,pred = compute(model,e,h,freq,pos,args.depth,cache)
                write(kind="article",i=i,arm=k+"_"+v,
                      **metrics(pred[:,args.prefix:],teacher[:,args.prefix:],labels))
        write(kind="complete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--prefix",type=int,default=64)
    p.add_argument("--depth",type=int,default=8)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
