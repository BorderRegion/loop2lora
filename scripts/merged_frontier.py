"""Lock the ordinary merged model and measure independent text, tasks, and persistent single-stream decode."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn

import arc_depth
from decode import ContiguousKV, native_check, run_token, starts
from evaluate import metrics
from huginn_runtime import article_panel, initial, load_model, step, sync
from internal_gates import Bank
from return_head import coda


WEIGHTS = "0ca9d3a0022f5328c1a3b5460a5f5f730e5ec749e31cafeb8365c0702b30e4d8"


class MergedWeights:
    def __init__(self,model,path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS:
            raise ValueError("checkpoint differs from the registered ordinary baseline")
        saved = torch.load(path,map_location="cpu",weights_only=True)
        if saved["arm"] != "lora":
            raise ValueError("only ordinary LoRA can be fully merged")
        with ExitStack() as stack:
            bank = Bank(model,stack)
            bank.restore(saved,"lora")
            bank.merge()
            self.replacements = [(m.source,nn.Parameter(m.merged,requires_grad=False)) for m in bank.linears.values()]

    @contextmanager
    def apply(self):
        with ExitStack() as stack:
            for module,weight in self.replacements:
                stack.callback(setattr,module,"weight",module.weight)
                module.weight = weight
            yield


def writer(f):
    def write(**r):
        f.write(json.dumps(r,allow_nan=False)+"\n")
    return write


@torch.inference_mode()
def text_panel(args,model,tok,merged):
    previous = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if previous[-1]["kind"] != "complete":
        raise ValueError("missing independent reference")
    lookup = {(r["corpus"],r["i"],r["arm"]):r for r in previous if r["kind"]=="article"}
    docs = [("wiki_test",i,meta,ids) for i,(meta,ids) in
            enumerate(article_panel(args.assets/"test.parquet",tok,96,16,62201))]
    for i,rec in enumerate(json.loads(args.books.read_text())["records"]):
        docs.append(("pg19",i,{k:v for k,v in rec.items() if k!="tokens"},torch.tensor(rec["tokens"][:257])))
    ref_docs = {(r["corpus"],r["i"]):r for r in previous if r["kind"]=="document"}
    improvements = {"wiki_test":[],"pg19":[]}
    with (args.outdir/"text.jsonl").open("x",buffering=1) as out:
        write = writer(out)
        write(kind="setup",checkpoint_sha256=WEIGHTS,reference=previous[0],panels=list(improvements))
        for corpus,i,meta,ids in docs:
            desc = ref_docs[corpus,i]
            if meta != desc["metadata"] or len(ids)-1 != desc["length"]:
                raise ValueError("historical document identity mismatch")
            ids = ids.to(args.device)
            pos = torch.arange(len(ids)-1,device=args.device)
            freq = model.freqs_cis.index_select(1,pos)
            e,_ = model.embed_inputs(ids[None,:-1],position_ids=pos)
            h0 = initial(model,e,desc["seed"])
            h = h0
            logits = {}
            for t in range(1,9):
                h = step(model,h,e,freq,t)
                if t in (4,5,6,8):
                    logits[t] = coda(model,h,freq).log_softmax(-1)
            ref = logits[8]
            for d,q in logits.items():
                arm = f"native{d}"
                vals = metrics(q,ref,ids[1:])
                if max(abs(vals[k]-lookup[corpus,i,arm][k]) for k in vals) > .00001:
                    raise ValueError("frozen trajectory differs from E022")
                write(kind="article",corpus=corpus,i=i,arm=arm,**vals)
            with merged.apply():
                h = h0
                for t in range(1,5):
                    h = step(model,h,e,freq,t)
                q = coda(model,h,freq).log_softmax(-1)
            vals = metrics(q,ref,ids[1:])
            write(kind="article",corpus=corpus,i=i,arm="merged4",**vals)
            improvements[corpus].append(lookup[corpus,i,"native5"]["nll"]-vals["nll"])
            if i == 0:
                h = h0
                for t in range(1,5):
                    h = step(model,h,e,freq,t)
                restored = coda(model,h,freq).log_softmax(-1)
                if not torch.equal(restored,logits[4]):
                    raise ValueError("ordinary model failed restoration")
                write(kind="check",corpus=corpus,restore_max_error=0.)
        means = {k:sum(v)/len(v) for k,v in improvements.items()}
        proceed = all(v > 0 for v in means.values())
        write(kind="complete",nll_gain_over_native5=means,task_gate=proceed)
        print("independent text",means,"task gate",proceed,flush=True)
        return proceed


@torch.inference_mode()
def time_decode(args,model,tok,merged):
    docs = article_panel(args.assets/"test.parquet",tok,526,2,4770)
    arms = [("native4",4),("merged4",4),("native5",5),("native8",8)]
    with (args.outdir/"decode.jsonl").open("x",buffering=1) as out:
        write = writer(out)
        write(kind="setup",checkpoint_sha256=WEIGHTS,timed_tokens=12,panel=[m for m,_ in docs])
        with merged.apply():
            check = native_check(model,docs[0][1][None,:10].to(args.device),args.device,4,None)
            if max(check["max_logit"]) > .001:
                raise RuntimeError("merged persistent cache disagrees with native")
            write(kind="native_check",**check)
        for i,(_,ids) in enumerate(docs):
            ids = ids[None].to(args.device)
            for length in (128,512):
                states = starts(model,length,13,53300+i)
                positions = [torch.arange(length,device=args.device)]+[
                    torch.tensor([length+j],device=args.device) for j in range(13)]
                for name,depth in (arms if i==0 else reversed(arms)):
                    cache = ContiguousKV(length+13)
                    with merged.apply() if name=="merged4" else nullcontext():
                        ms = []
                        for j,(state,pos) in enumerate(zip(states,positions)):
                            x = ids[:,:length] if j==0 else ids[:,length+j-1:length+j]
                            sync(args.device)
                            start = perf_counter()
                            logits = run_token(model,x,state,pos,cache,depth)
                            sync(args.device)
                            ms.append(1000*(perf_counter()-start))
                    write(kind="timing",i=i,length=length,arm=name,prefill_ms=ms[0],warm_ms=ms[1],
                          decode_ms=ms[2:],slots=len(cache.tensors),cache_bytes=cache.bytes(),last_top=int(logits.argmax()))
                    del cache
        write(kind="complete")


def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    args.outdir.mkdir(exist_ok=True,parents=True)
    model,tok = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    merged = MergedWeights(model,args.checkpoint)
    if text_panel(args,model,tok,merged):
        time_decode(args,model,tok,merged)
        for name,depths in (("native",(4,5)),("merged",(4,))):
            opts = SimpleNamespace(assets=args.assets,parquet=args.arc,device=args.device,
                                   output=args.outdir/f"arc-{name}.jsonl",cap=768)
            with merged.apply() if name=="merged" else nullcontext():
                arc_depth.main(opts,(model,tok),depths,WEIGHTS if name=="merged" else None)
    (args.outdir/"completion.json").write_text(json.dumps(dict(seconds=perf_counter()-start))+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","arc","reference","checkpoint","outdir"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
