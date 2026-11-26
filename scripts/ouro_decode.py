"""Time single-token Ouro at long cache lengths with a controlled twofold redundancy."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from huginn_runtime import sync
from ouro_frontier import load_ouro


class Bank:
    def __init__(self,prefix,unique,copies):
        self.copies = copies
        self.unique = unique
        self.buffers = []
        for layer in prefix.layers:
            block = []
            for source in (layer.keys,layer.values):
                size = source.shape[2]
                base = source.repeat(1,1,(unique+size-1)//size,1)[:,:,:unique]
                h = unique*copies
                dest = source.new_empty(1,source.shape[1],h+copies,source.shape[3])
                dest[:,:,:h].copy_(base if copies==1 else base.repeat_interleave(copies,dim=2))
                block.append(dest)
            self.buffers.append(block)

    def update(self,key,value,layer_idx,cache_kwargs):
        k,v = self.buffers[layer_idx]
        k[:,:,-self.copies:].copy_(key)
        v[:,:,-self.copies:].copy_(value)
        return k,v

    def get_seq_length(self,layer_idx=0):
        return self.unique*self.copies

    def bytes(self):
        return sum(t.numel()*t.element_size() for pair in self.buffers for t in pair)


def sdpa(module,q,k,v,mask,scaling,dropout=0.,**kwargs):
    if q.shape[2]!=1 or mask is not None or dropout!=0. or module.num_key_value_groups!=1:
        raise ValueError("expected one unmasked query over valid previous and current positions")
    out = F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False,scale=scaling)
    return out.transpose(1,2).contiguous(),None


def decode(model,bank,x,pos,depth):
    model.model.total_ut_steps = depth
    return model(input_ids=x,position_ids=pos[None],cache_position=pos,past_key_values=bank,
                 attention_mask={"full_attention":None},use_cache=True,exit_at_step=depth-1).logits[0,-1]


def difference(reference,other):
    a,b = reference.float(),other.float()
    la,lb = a.log_softmax(-1),b.log_softmax(-1)
    if not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("nonfinite logits")
    return dict(max_logit=(a-b).abs().max().item(),kl=(la.exp()*(la-lb)).sum().item(),
                reference_top=a.argmax().item(),other_top=b.argmax().item())


def native_check(model,source,prefix,x,device,write):
    pos = torch.tensor([64],device=device)
    static = Bank(prefix,64,1)
    for depth in (2,4):
        dynamic = DynamicCache.from_legacy_cache(prefix.to_legacy_cache())
        model.model.total_ut_steps = 4
        ref = model(input_ids=x,cache_position=pos,past_key_values=dynamic,use_cache=True,
                    exit_at_step=depth-1).logits[0,-1]
        for backend in ("eager","sdpa"):
            with patch.object(source,"eager_attention_forward",sdpa) if backend=="sdpa" else nullcontext():
                other = decode(model,static,x,pos,depth)
            diff = difference(ref,other)
            write(kind="native_check",depth=depth,backend=backend,**diff)
            if diff["kl"] > (.0001 if backend=="eager" else .01):
                raise ValueError(f"short native {backend} readout mismatch: {diff}")


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    model,_,source = load_ouro(args.ouro,args.device)
    if model.model.total_ut_steps!=4 or len(model.model.layers)!=24:
        raise ValueError("unexpected Ouro architecture")
    original = [json.loads(s) for s in args.original.read_text().splitlines()]
    if original[-1]["kind"]!="complete":
        raise ValueError("incomplete Ouro reference")
    seed_ids = torch.arange(1,65,device=args.device)[None]
    x = torch.tensor([[65]],device=args.device)
    prefix = DynamicCache()
    prefix.append_new_layers(95)
    prefix = model(input_ids=seed_ids,use_cache=True,past_key_values=prefix,exit_at_step=3).past_key_values
    if len(prefix.layers)!=96 or prefix.get_seq_length()!=64:
        raise ValueError("unexpected source cache geometry")
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=original[0]["revision"],torch=str(torch.__version__),
              source_ids=[1,64],current_id=65,unique_prefix_repeated=True,lengths=args.lengths,
              trials=9,order="rotating order with direction reversed every three trials")
        native_check(model,source,prefix,x,args.device,write)
        for length in args.lengths:
            if length%2:
                raise ValueError("expected even logical length")
            full = Bank(prefix,length//2,2)
            half = Bank(prefix,length//2,1)
            pos = torch.tensor([length],device=args.device)
            arms = {"full4":(full,4),"half4":(half,4),"full2":(full,2)}
            write(kind="banks",length=length,full_allocated=full.bytes(),half_allocated=half.bytes())
            for backend in ("eager","sdpa"):
                with patch.object(source,"eager_attention_forward",sdpa) if backend=="sdpa" else nullcontext():
                    warm = {k:decode(model,b,x,pos,d) for k,(b,d) in arms.items()}
                    write(kind="duplicate_check",length=length,backend=backend,
                          **difference(warm["full4"],warm["half4"]))
                    for trial in range(9):
                        order = list(arms)
                        if trial//3%2:
                            order.reverse()
                        shift = trial%3
                        for name in order[shift:]+order[:shift]:
                            bank,depth = arms[name]
                            sync(args.device)
                            tick = perf_counter()
                            out_logits = decode(model,bank,x,pos,depth)
                            sync(args.device)
                            ms = 1000*(perf_counter()-tick)
                            write(kind="timing",length=length,backend=backend,arm=name,trial=trial,
                                  ms=ms,top=out_logits.argmax().item())
            del arms,bank,full,half
            if args.device=="musa":
                torch.musa.empty_cache()
            print("timed",length,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ouro",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--lengths",type=int,nargs="+",default=[512,16384,32768])
    main(p.parse_args())
