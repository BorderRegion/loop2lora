"""Test token-specific, privileged FFN group selection on its own recurrent trajectory."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
import transformers

from evaluate import read_row
from ffn_jump import ANCHORS
from huginn_runtime import initial, load_model, step, sync


MODEL = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
DATA = "b08601e04326c79dfdd32d625aee71d232d685c3"


def choose(old, current, norms, group):
    change = (current.float()-old.float()).square()*norms
    score = change.unflatten(-1, (-1,group)).sum(-1)
    if score.shape[-1] % 4:
        raise ValueError("fractional group budget")
    ids = score.topk(score.shape[-1]//4, dim=-1, sorted=False).indices
    mask = torch.zeros_like(score, dtype=torch.bool).scatter_(-1,ids,True)
    mixed = torch.where(mask.unsqueeze(-1), current.unflatten(-1,(-1,group)),
                        old.unflatten(-1,(-1,group))).flatten(-2)
    return mixed, torch.stack((score.gather(-1,ids).sum(), score.sum()))


def check():
    old = torch.tensor([[2.,1.,4.,2.,3.,-2.,5.,4.], [-1.,3.,0.,6.,1.,-1.,4.,0.]])
    current = old + torch.tensor([[1.,1.,3.,4.,1.,0.,1.,2.], [4.,2.,0.,1.,0.,2.,1.,3.]])
    norms = torch.ones(8)
    mixed, en = choose(old, current, norms, 2)
    target = old.clone()
    target[0,2:4] = current[0,2:4]
    target[1,:2] = current[1,:2]
    mat = torch.arange(24).reshape(3,8).float()
    if not torch.equal(mixed,target) or en[0].item()!=45 or not torch.equal(
        mixed@mat.T, old@mat.T+(mixed-old)@mat.T
    ):
        raise ValueError("group scores, row addresses or down-projection update differ")
    singleton, exact = choose(old, current, norms, 1)
    if exact[0]<en[0] or (singleton!=old).sum(-1).tolist()!=[2,2]:
        raise ValueError("fine-grained support violates equal width")


def evaluate(logp,teacher,labels):
    kl = (teacher.exp()*(teacher-logp)).sum(-1)[0].float().cpu()
    nll = -logp[0].gather(-1,labels[:,None])[:,0].float().cpu()
    top = logp[0].argmax(-1).cpu()
    matched = (top==teacher[0].argmax(-1).cpu()).float()
    return dict(kl=kl.mean().item(),nll=nll.mean().item(),top1=matched.mean().item(),
                token_kl=kl.tolist(),token_nll=nll.tolist(),top=top.tolist())


class Partial:
    def __init__(self, model, group):
        self.layers = [block.mlp for block in model.transformer.core_block]
        self.norms = [layer.proj.weight.float().square().sum(0) for layer in self.layers]
        self.group = group
        self.previous = {}
        self.energy = []

    def forward(self, layer_id, x):
        layer = self.layers[layer_id]
        gate, up = layer.fc(x).chunk(2,-1)
        current = layer.nonlin(gate)*up
        if self.depth not in ANCHORS:
            current, score = choose(self.previous[layer_id], current, self.norms[layer_id], self.group)
            self.energy.append((self.depth,layer_id,score))
        self.previous[layer_id] = current
        return layer.proj(current)

    def install(self, stack):
        for i,layer in enumerate(self.layers):
            stack.enter_context(patch.object(layer,"forward",partial(self.forward,i)))


def run(args):
    torch.set_num_threads(8)
    check()
    if args.check:
        print("group selection and incremental down-projection agree")
        return
    start = perf_counter()
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    old = {(r["i"],r["arm"]):r for l in args.reference.read_text().splitlines()
           if (r:=json.loads(l))["kind"]=="article"}
    if panel[-1]["kind"]!="complete" or panel[0]["seed"]!=261126:
        raise ValueError("different validation panel")
    dev = [r for r in panel if r.get("partition")=="evaluation"]
    if [r["i"] for r in dev] != list(range(32,48)):
        raise ValueError("different article order")
    with args.output.open("x", buffering=1) as stream:
        def emit(**row):
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        model,_ = load_model(args.assets/"huginn", args.device)
        pos = torch.arange(panel[0]["length"],device=args.device)
        freq = model.freqs_cis.index_select(1,pos)
        def head(h):
            return model.predict_from_latents(h, position_ids=pos).logits.log_softmax(-1)
        emit(kind="setup",revision=MODEL,data_revision=DATA,
             panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),
             torch=str(torch.__version__),transformers=transformers.__version__,device=torch.musa.get_device_name(),
             anchors=sorted(ANCHORS),fraction=.25,groups=[32,1],seed=panel[0]["seed"])
        scores = {}
        reason = None
        began = perf_counter()
        for doc in dev:
            i = doc["i"]
            row = read_row(args.scratch,i)
            if hashlib.sha256(row["ids"].numpy().astype("<i8").tobytes()).hexdigest()!=doc["sha256"]:
                raise ValueError("different input tokens")
            emit(kind="document",i=i,article=doc["article"],sha256=doc["sha256"],offset=doc["offset"],
                 labels=row["ids"][1:].tolist())
            embeds = row["e"][None].to(args.device)
            labels = row["ids"][1:].to(args.device)
            teacher = head(row["h16"][None].to(args.device))
            scores[i] = {}
            def record(arm,h):
                m = evaluate(head(h),teacher,labels)
                scores[i][arm] = m
                emit(kind="arm",i=i,arm=arm,**m)
                return m
            h = initial(model,embeds,panel[0]["seed"]+i)
            for t in range(1,17):
                h = step(model,h,embeds,freq,t)
                if t in (8,12,16) and not torch.equal(h[0].cpu(),row[f"h{t}"]):
                    raise ValueError("native trajectory differs")
                if t in (11,14,15,16):
                    m = record(f"native{t}",h)
                    if t==11 and any(abs(m[key]-old[i,"native11"][key])>1e-5 for key in ("kl","nll","top1")):
                        raise ValueError("different native11 distribution")
            for group in (32,1):
                runner = Partial(model,group)
                h = initial(model,embeds,panel[0]["seed"]+i)
                with ExitStack() as stack:
                    runner.install(stack)
                    for t in range(1,17):
                        runner.depth = t
                        h = step(model,h,embeds,freq,t)
                        if t==2 and not torch.equal(h[0].cpu(),row["h2"]):
                            raise ValueError("recomposed dense SwiGLU does not match the original")
                record(f"group{group}",h)
                values = torch.stack([en for _,_,en in runner.energy]).tolist()
                emit(kind="retained",i=i,group=group,visits=[
                    [t,l,*v] for (t,l,_),v in zip(runner.energy,values,strict=True)])
            sync(args.device)
            print(i,{k: round(v["kl"],5) for k,v in scores[i].items()},flush=True)
            if len(scores)==4:
                avg = lambda arm,metric: mean(v[arm][metric] for v in scores.values())
                gate = (avg("group32","kl")<=avg("native14","kl") and
                        avg("group32","nll")<=avg("native14","nll")+.03)
                reason = "group32 fails native14" if not gate else (
                    "first four time cap" if perf_counter()-began>40 else None)
                emit(kind="gate",after=4,passed=gate,elapsed_s=perf_counter()-began,reason=reason)
                if reason:
                    break
        emit(kind="complete",documents=len(scores),seconds=perf_counter()-start,reason=reason)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","scratch","panel","reference"):
        p.add_argument(key,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    with torch.inference_mode():
        run(p.parse_args())
