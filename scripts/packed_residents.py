"""Measure true dense-three versus four-bit-three warm serving on independent 32K prompts."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers

from core_depth_report import read
from fused_packed_read import FusedThird
from huginn_runtime import sync
from layer_history import REV, digest
from ouro_frontier import load_ouro
from packed_third import PackedReader
from prefill_dependencies import source_ids
from prompt_kv import last_prompt
from recurrent_prefill import SharedPromptReader, prompt_sources
from request_budget import fused
from resident_requests import LastState, SlabAllocation, SlabDense, STEPS, check_ports, memory, replay


class SlabPacked(SlabAllocation,FusedThird):
    pass


def chunked(module,h,forward,chunk):
    if h.shape[1]<=chunk:
        return forward(module,h)
    out=torch.empty_like(h)
    for a in range(0,h.shape[1],chunk):
        b=min(a+chunk,h.shape[1])
        out[:,a:b].copy_(forward(module,h[:,a:b]))
    return out


def chunk_context(model,stream,chunk):
    if chunk is None:
        return nullcontext()
    typ=type(model.model.layers[0].mlp)
    original=typ.forward
    def wrapped(module,h):
        if stream.location[0]==2:
            return chunked(module,h,original,chunk)
        return original(module,h)
    return patch.object(typ,"forward",wrapped)


def check_chunk():
    h=torch.arange(3*17*7).reshape(3,17,7).float()
    def op(module,x):
        return (x+2)*x.square()-1
    if not torch.equal(chunked(None,h,op,4),op(None,h)):
        raise ValueError("chunked nonlinearity changed positions")


def short_check(model,source,ids,chunk=None):
    test=ids[:512]
    pos=torch.arange(len(test),device=ids.device)
    with patch.object(source,"eager_attention_forward",fused):
        with patch.object(model.model,"total_ut_steps",3):
            _,states,_=model.model(input_ids=test[None],attention_mask={"full_attention":None},use_cache=False)
        stream=LastState(3)
        with chunk_context(model,stream,min(chunk,128) if chunk else None):
            candidate=stream(model,test,pos)[0]
    return float((candidate-states[-1]).abs().max())


def build_lane(model,source,ids,bank_class,stream,chunk=None):
    n=len(ids)-64
    bank=bank_class(n,len(ids),prompt_sources("three"))
    calls=0
    def capture(module,q,k,v,mask,scaling,**kwargs):
        nonlocal calls
        depth,l=divmod(calls,24)
        calls+=1
        if module.layer_idx!=l:
            raise ValueError("different prefill order")
        bank.store(depth,l,k,v)
        return fused(module,q,k,v,mask,scaling,**kwargs)
    with patch.object(source,"eager_attention_forward",capture),chunk_context(model,stream,chunk):
        stream(model,ids[:n],torch.arange(n,device=ids.device))
    if calls!=72 or any(p is None for p in bank.buffers):
        raise ValueError("incomplete dense-three prefill")
    first=last_prompt(model,source,bank,ids)
    return SimpleNamespace(ids=ids,bank=bank,reader=None,first=first)


def run_layout(model,source,inputs,layout,refs,stream,emit,device,chunk=None):
    torch.musa.empty_cache()
    torch.musa.reset_peak_memory_stats()
    packed=layout=="packed"
    lanes=[]
    for i,ids in enumerate(inputs[:3 if packed else 2]):
        tick=perf_counter()
        lane=build_lane(model,source,ids,SlabPacked if packed else SlabDense,stream,chunk if packed and i==2 else None)
        lanes.append(lane)
        sync(device)
        n=lane.bank.prefix
        if (int(lane.first.argmax())!=refs[i]["top"][0] or
                abs(float(-lane.first[int(ids[n])])-refs[i]["nll"][0])>.02):
            raise ValueError("changed first response")
        emit(kind="resident",layout=layout,count=len(lanes),seconds=perf_counter()-tick,
             cache_bytes=sum(l.bank.bytes() for l in lanes),**memory())
        print(layout,"resident",len(lanes),round(memory()["peak"]/2**30,3),flush=True)
    for i,lane in enumerate(lanes):
        lane.reader=(PackedReader if packed else SharedPromptReader)(lane.bank,model,device)
        sync(device)
        emit(kind="directory",layout=layout,ready=i+1,bytes=lane.reader.means.bytes(),**memory())
    widths=(2,3) if packed else (2,)
    for w in widths:
        replay(model,source,lanes[:w],2,device)
    results={}
    for order,w in enumerate(widths+widths[::-1]):
        lp,seconds,times=replay(model,source,lanes[:w],STEPS,device)
        if w in results and not torch.equal(lp,results[w]):
            raise ValueError("fixed-shape repeated batch changed")
        results[w]=lp
        emit(kind="batch",layout=layout,width=w,order=order,seconds=seconds,step_s=times,
             top=lp.argmax(-1).T.tolist(),**memory())
        print(layout,w,round(seconds,3),flush=True)
    for i,lane in enumerate(lanes):
        single,seconds,times=replay(model,source,[lane],STEPS,device)
        p=single[:,0]
        gold=lane.ids[lane.bank.prefix+1:lane.bank.prefix+1+STEPS].cpu()
        nll=-p.gather(1,gold[:,None]).flatten()
        if (p.argmax(-1).tolist()!=refs[i]["top"][1:1+STEPS] or
                max(abs(a-b) for a,b in zip(nll.tolist(),refs[i]["nll"][1:1+STEPS],strict=True))>.001):
            raise ValueError("different independent per-book output")
        q=results[len(lanes)][:,i]
        emit(kind="quality",layout=layout,i=i,seconds=seconds,step_s=times,
             token_kl=(p.exp()*(p-q)).sum(-1).tolist(),
             nll_excess=(-q.gather(1,gold[:,None]).flatten()-nll).tolist(),
             equal_top=(p.argmax(-1)==q.argmax(-1)).tolist())


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    check_ports()
    if args.chunk:
        check_chunk()
    if args.check:
        print("chunked final-row write and independent request ports verified")
        return
    packed,dense=read(args.packed),read(args.dense)
    gate=json.loads(args.gate.read_text())
    if not gate["gate"] or not (packed[0]["revision"]==dense[0]["revision"]==gate["revision"]==REV):
        raise ValueError("single-request gate or checkpoint mismatch")
    docs={r["i"]:r for r in packed if r["kind"]=="document"}
    baselines={"packed":{r["i"]:r for r in packed if r["kind"]=="arm" and r["arm"]=="packed"},
               "dense":{r["i"]:r for r in dense if r["kind"]=="arm" and r["arm"]=="three"}}
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,device=torch.musa.get_device_name(),torch=str(torch.__version__),
             transformers=transformers.__version__,device_bytes=torch.musa.get_device_properties(0).total_memory,
             steps=STEPS,prefix=packed[0]["prefix"],seed=76001,books=docs,panel_sha256=packed[0]["panel_sha256"])
        model,tok,source=load_ouro(args.ouro,args.device)
        inputs=[]
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=3)):
            if (name,offset,digest(cpu))!=(docs[i]["name"],docs[i]["char_offset"],docs[i]["token_sha256"]):
                raise ValueError("different 32K request")
            inputs.append(cpu.to(args.device))
        if args.chunk:
            emit(kind="chunk",rows=args.chunk,request=2,depth=2)
        error=short_check(model,source,inputs[0],args.chunk)
        emit(kind="short_check",max_state=error)
        reason="three-loop state mismatch" if error else None
        stream=LastState(3)
        for layout in ("packed","dense"):
            if reason:
                break
            try:
                run_layout(model,source,inputs,layout,baselines[layout],stream,emit,args.device,args.chunk)
            except torch.OutOfMemoryError as exc:
                reason="device allocation failed"
                emit(kind="allocation_failure",layout=layout,location=stream.location,trace=traceback.format_exc().splitlines()[-18:],
                     message=str(exc).splitlines()[0][:900],**memory())
            if layout=="packed" and not reason and perf_counter()-start>(95 if args.chunk else 92):
                reason="packed time limit"
        emit(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","packed","dense","gate"):
        p.add_argument(name,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--chunk",type=int,choices=(2048,))
    p.add_argument("--check",action="store_true")
    p.add_argument("--device",default="musa")
    main(p.parse_args())
