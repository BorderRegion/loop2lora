"""Cross the attention and FFN computations in Huginn's fifth pass, after four true passes."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from candidate_margins import FourBit, documents, fingerprint, passes, readout
from causal_control import REV
from evaluate import metrics
from huginn_runtime import initial, load_model, step, sync


class Trace:
    def __init__(self,model):
        self.blocks = list(model.transformer.core_block)
        self.attention = []
        self.ffn = []
        self.kv = []
        self.native = F.scaled_dot_product_attention

    def capture(self,stack):
        def store(out,module,args,value):
            out.append(value)
        for block in self.blocks:
            for module,bank in ((block.attn,self.attention),(block.mlp,self.ffn)):
                stack.enter_context(module.register_forward_hook(partial(store,bank)))
        def record(q,k,v,*args,**kwargs):
            self.kv.append((k,v))
            return self.native(q,k,v,*args,**kwargs)
        stack.enter_context(patch.object(F,"scaled_dot_product_attention",record))

    def intervene(self,stack,attention,ffn):
        if not all(len(bank)==len(self.blocks)==4 for bank in (self.attention,self.ffn,self.kv)):
            raise ValueError("incomplete fourth pass")
        counts = {"attn_replay":0,"ffn_replay":0,"reads":0}
        def replay(key,bank,i,*args,**kwargs):
            counts[key]+=1
            return bank[i]
        for i,block in enumerate(self.blocks):
            if attention=="replay":
                stack.enter_context(patch.object(block.attn,"forward",partial(replay,"attn_replay",self.attention,i)))
            if ffn=="replay":
                stack.enter_context(patch.object(block.mlp,"forward",partial(replay,"ffn_replay",self.ffn,i)))
        def attend(q,k,v,*args,**kwargs):
            i = counts["reads"]
            counts["reads"]+=1
            if attention=="oldkv":
                k,v = self.kv[i]
            return self.native(q,k,v,*args,**kwargs)
        stack.enter_context(patch.object(F,"scaled_dot_product_attention",attend))
        return counts


@torch.inference_mode()
def run(args):
    torch.set_num_threads(8)
    begin = perf_counter()
    ref = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if (ref[-1]["kind"]!="complete" or ref[0]["revision"]!=REV or
        fingerprint(args.assets/"test.parquet")!=ref[0]["wiki_test_sha256"] or
        fingerprint(args.books)!=ref[0]["pg19_panel_sha256"]):
        raise ValueError("different E114 panel")
    docs = {(r["corpus"],r["i"]):r for r in ref if r["kind"]=="document"}
    old = {(r["corpus"],r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r,allow_nan=False)+"\n")
        model,tok = load_model(args.assets/"huginn", args.device)
        model.requires_grad_(False)
        quant = FourBit(model)
        emit(kind="setup",reference=ref[0],reference_sha256=fingerprint(args.reference),torch=str(torch.__version__),
             device=torch.musa.get_device_name(),threshold=.5)
        for corpus,i,meta,cpu in documents(args,tok):
            doc = docs[corpus,i]
            if meta!=doc["meta"] or cpu[1:].tolist()!=doc["labels"]:
                raise ValueError("different text window")
            ids = cpu.to(args.device)
            pos = torch.arange(len(cpu)-1,device=args.device)
            e,_ = model.embed_inputs(ids[None,:-1],position_ids=pos)
            h0 = initial(model,e,doc["seed"])
            freq = model.freqs_cis.index_select(1,pos)
            teacher = passes(model,e,h0,freq,(8,))[8][1].log_softmax(-1)
            def record(arm,lp,source=None,calls=None):
                m = metrics(lp[None],teacher[None],ids[1:])
                chosen = lp.argmax(-1).tolist()
                if source:
                    target = old[corpus,i,source]
                    if chosen!=target["chosen"] or any(abs(m[k]-target[k])>1e-5 for k in ("kl","nll","top1")):
                        raise ValueError("native precision or depth drift")
                emit(kind="arm",corpus=corpus,i=i,arm=arm,**m,chosen=chosen,calls=calls)
            emit(kind="document",corpus=corpus,i=i,seed=doc["seed"],token_sha256=doc["token_sha256"])
            record("bf8",teacher,"bf8")
            with quant.apply():
                h = h0
                for t in (1,2,3):
                    h = step(model,h,e,freq,t)
                trace = Trace(model)
                with ExitStack() as stack:
                    trace.capture(stack)
                    h4 = step(model,h,e,freq,4)
                record("q4",readout(model,h4,freq)[1].log_softmax(-1),"q4")
                for attention in ("current","oldkv","replay"):
                    for ffn in ("current","replay"):
                        with ExitStack() as stack:
                            counts = trace.intervene(stack,attention,ffn)
                            h5 = step(model,h4,e,freq,5)
                        if counts!={"attn_replay":4*int(attention=="replay"),"ffn_replay":4*int(ffn=="replay"),
                                    "reads":4*int(attention!="replay")}:
                            raise ValueError("incorrect branch visit counts")
                        arm = f"{attention}_{ffn}"
                        lp = readout(model,h5,freq)[1].log_softmax(-1)
                        record(arm,lp,"q5" if arm=="current_current" else None,counts)
            if i==0:
                print(corpus,"first audited",round(perf_counter()-begin,1),flush=True)
        sync(args.device)
        emit(kind="complete",seconds=perf_counter()-begin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","books","reference","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
