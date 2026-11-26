"""Run independent 32K requests side by side over one frozen Ouro weight call."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers

import real_row_refresh
from coalesced_refresh import Execution
from core_depth_report import read
from huginn_runtime import sync
from layer_history import REV, digest
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt
from recurrent_prefill import SharedPromptBank, SharedPromptReader
from refresh_storage import CompactBank, CompactReader, check_storage
from request_budget import fused


STEPS = 24


class SlabAllocation:
    def allocate_source(self,sample,depth,layer,component,length):
        if not hasattr(self,"slabs"):
            self.slabs={}
        if depth not in self.slabs:
            if sample.device.type=="musa":
                torch.musa.empty_cache()
            self.slabs[depth]=sample.new_empty((24,2,1,sample.shape[1],length,sample.shape[-1]))
        return self.slabs[depth][layer,component]


class SlabDense(SlabAllocation,SharedPromptBank):
    pass


class SlabCompact(SlabAllocation,CompactBank):
    pass


class LastState:
    def __init__(self,steps=2):
        self.location=None
        self.steps=steps

    def __call__(self,model,ids,positions):
        core=model.model
        h=core.embed_tokens(ids[None])
        pos=positions[None]
        rotary=core.rotary_emb(h,pos)
        for depth in range(self.steps):
            for index,layer in enumerate(core.layers):
                self.location=(depth,index)
                h=layer(h,attention_mask=None,position_ids=pos,past_key_value=None,use_cache=False,
                        cache_position=positions,position_embeddings=rotary,current_ut=depth)
            h=core.norm(h)
        self.location=None
        return (h,)


def check_last_cpu():
    observed=[]
    def layer(h,**kwargs):
        observed.append((h.clone(),kwargs["current_ut"],kwargs["cache_position"].clone()))
        return h+kwargs["position_embeddings"]+kwargs["current_ut"]
    ids=torch.tensor([3.,7.,5.])
    pos=torch.arange(3)
    core=SimpleNamespace(embed_tokens=lambda x:x[...,None],rotary_emb=lambda h,p:p[...,None].float(),
                         layers=[layer,layer],norm=lambda h:h*.5)
    actual=LastState()(SimpleNamespace(model=core),ids,pos)[0]
    expected=ids[None,:,None]
    for d in (0,1):
        for j in (0,1):
            previous,depth,at=observed[2*d+j]
            if depth!=d or not torch.equal(at,pos) or not torch.equal(previous,expected):
                raise ValueError("changed recurrent inputs")
            expected=expected+pos[None,:,None]+d
        expected=expected*.5
    if not torch.equal(actual,expected):
        raise ValueError("different final state")


class Ports:
    def __init__(self, lanes):
        self.lanes = lanes

    def update(self, key, value, slot, cache_kwargs):
        if key.shape[0]!=len(self.lanes):
            raise ValueError("a request has no native KV row")
        for j,lane in enumerate(self.lanes):
            if lane.reader.count!=slot:
                raise ValueError("wrong physical layer or recurrence")
            lane.bank.update(key[j:j+1],value[j:j+1],slot,cache_kwargs)
        return key,value

    def attend(self,module,q,k,v,mask,scaling,**kwargs):
        outputs=[]
        for j,lane in enumerate(self.lanes):
            key,value=lane.bank.buffers[lane.reader.count]
            out,_=lane.reader(module,q[j:j+1],key,value,mask,scaling,**kwargs)
            outputs.append(out)
        return torch.cat(outputs,dim=0),None

    def get_seq_length(self,layer_idx=0):
        return self.lanes[0].bank.pos


def check_ports():
    class Bank:
        def __init__(self,i):
            self.pos=i+1
            self.buffers=[(torch.full((1,1,6,1),-9.),torch.full((1,1,6,1),-9.))]
        def update(self,k,v,slot,args):
            for a,b in zip(self.buffers[slot],(k,v),strict=True):
                a[:,:,self.pos:self.pos+1].copy_(b)
    class Read:
        def __init__(self,pos):
            self.pos,self.count=pos,0
        def __call__(self,module,q,k,v,mask,scaling):
            self.count+=1
            return (q+k[:,:,self.pos:self.pos+1]-v[:,:,self.pos:self.pos+1]).transpose(1,2),None
    lanes=[SimpleNamespace(bank=Bank(i),reader=Read(i+1)) for i in range(3)]
    x=torch.tensor([3.,7.,11.]).reshape(3,1,1,1)
    ports=Ports(lanes)
    ports.update(x,-2*x,0,{})
    y,_=ports.attend(None,2*x,None,None,None,1.)
    if not torch.equal(y,5*x) or any(int((l.bank.buffers[0][0]!=-9).sum())!=1 for l in lanes):
        raise ValueError("request histories not isolated")


def make_lane(model,source,ids,compact,device,slabs,defer):
    engine=Execution(device,None)
    n=len(ids)-64
    dense_bank,compact_bank=(SlabDense,SlabCompact) if slabs else (SharedPromptBank,CompactBank)
    with patch.object(real_row_refresh,"SharedPromptBank",compact_bank if compact else dense_bank):
        bank,_=engine(model,source,ids[:n],len(ids),"fixed")
    first=last_prompt(model,source,bank,ids)
    reader=None if defer else (CompactReader if compact else SharedPromptReader)(bank,model,device)
    return SimpleNamespace(bank=bank,reader=reader,ids=ids,first=first)


def replay(model,source,lanes,steps,device):
    prefix=lanes[0].bank.prefix
    positions=torch.arange(prefix,prefix+steps,device=device)
    tokens=torch.stack([l.ids[prefix:prefix+steps] for l in lanes])
    ports=Ports(lanes)
    single=len(lanes)==1
    lp=[]
    times=[]
    sync(device)
    start=perf_counter()
    model.model.total_ut_steps=4
    with patch.object(source,"eager_attention_forward",lanes[0].reader if single else ports.attend):
        for j in range(steps):
            tick=perf_counter()
            at=positions[j:j+1]
            for lane in lanes:
                lane.bank.pos=prefix+j
                lane.reader.begin(prefix+j)
            x=tokens[:,j:j+1].contiguous()
            if single:
                scores=decode(model,lanes[0].bank,x,at,4)[None]
            else:
                scores=model(input_ids=x,position_ids=at[None].expand(len(lanes),-1),cache_position=at,
                             past_key_values=ports,attention_mask={"full_attention":None},use_cache=True,
                             exit_at_step=3).logits[:,-1]
            if any(l.reader.count!=96 for l in lanes):
                raise ValueError("missing recurrent visit")
            lp.append(scores.float().log_softmax(-1).cpu())
            sync(device)
            times.append(perf_counter()-tick)
    wall=perf_counter()-start
    return torch.stack(lp),wall,times


def memory():
    return dict(allocated=torch.musa.memory_allocated(),reserved=torch.musa.memory_reserved(),
                peak=torch.musa.max_memory_allocated())


def group(model, source, texts, compact, baseline, emit, device, slabs, defer):
    name="compact" if compact else "dense"
    torch.musa.empty_cache()
    torch.musa.reset_peak_memory_stats()
    lanes=[]
    for i,ids in enumerate(texts if compact else texts[:2]):
        tick=perf_counter()
        lanes.append(make_lane(model,source,ids,compact,device,slabs,defer))
        sync(device)
        if int(lanes[-1].first.argmax())!=baseline[i]["top"][0]:
            raise ValueError("wrong last-prompt output")
        emit(kind="resident",layout=name,count=len(lanes),cache_bytes=sum(l.bank.bytes() for l in lanes),
             directories=0 if defer else len(lanes),seconds=perf_counter()-tick,**memory())
        print(name,"resident",len(lanes),round(memory()["peak"]/2**30,2),flush=True)
    if defer:
        for i,lane in enumerate(lanes):
            tick=perf_counter()
            lane.reader=(CompactReader if compact else SharedPromptReader)(lane.bank,model,device)
            sync(device)
            emit(kind="directory",layout=name,ready=i+1,bytes=lane.reader.means.bytes(),
                 seconds=perf_counter()-tick,**memory())
    widths=(2,3) if compact else (2,)
    for w in widths:
        replay(model,source,lanes[:w],2,device)
    results={}
    for j,width in enumerate(widths+widths[::-1]):
        outputs,wall,times=replay(model,source,lanes[:width],STEPS,device)
        if width in results and not torch.equal(results[width],outputs):
            raise ValueError("a fixed-shape repeated batch changed its output")
        results[width]=outputs
        emit(kind="batch",layout=name,width=width,order=j,seconds=wall,step_s=times,
             top=outputs.argmax(-1).T.tolist(),**memory())
        print(name,width,round(wall,3),flush=True)
    if compact:
        for i,lane in enumerate(lanes):
            outputs,wall,times=replay(model,source,[lane],STEPS,device)
            lp=outputs[:,0]
            gold=lane.ids[lane.bank.prefix+1:lane.bank.prefix+1+STEPS].cpu()
            nll=-lp.gather(1,gold[:,None]).flatten()
            if (lp.argmax(-1).tolist()!=baseline[i]["top"][1:1+STEPS] or
                    max(abs(x-y) for x,y in zip(nll.tolist(),baseline[i]["nll"][1:1+STEPS],strict=True))>.001):
                raise ValueError("different independent single-request reference")
            diff=results[3][:,i]
            kl=(lp.exp()*(lp-diff)).sum(-1)
            excess=-diff.gather(1,gold[:,None]).flatten()-nll
            emit(kind="quality",i=i,seconds=wall,step_s=times,token_kl=kl.tolist(),nll_excess=excess.tolist(),
                 agreement=(lp.argmax(-1)==diff.argmax(-1)).tolist())
    return results[2]


@torch.inference_mode()
def main(args):
    tick=perf_counter()
    torch.set_num_threads(8)
    check_ports()
    check_last_cpu()
    with (patch("refresh_storage.SharedPromptBank",SlabDense),patch("refresh_storage.CompactBank",SlabCompact)):
        check_storage()
    if args.check:
        print("three request KV writes and attention readouts are isolated")
        return
    rows=read(args.reference)
    if rows[0]["revision"]!=REV or rows[-1]["reason"]:
        raise ValueError("incomplete storage reference")
    docs={r["i"]:r for r in rows if r["kind"]=="document"}
    base={r["i"]:r for r in rows if r["kind"]=="arm" and r["arm"]=="compact"}
    model,tok,source=load_ouro(args.ouro,args.device)
    inputs=[]
    for i,(name,offset,ids) in enumerate(source_ids(args,tok,count=3)):
        if (name,offset,digest(ids))!=(docs[i]["name"],docs[i]["char_offset"],docs[i]["token_sha256"]):
            raise ValueError("different 32K request")
        inputs.append(ids.to(args.device))
    with args.output.open("x",buffering=1) as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,torch=str(torch.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name(),total_device_bytes=torch.musa.get_device_properties(0).total_memory,
             steps=STEPS,books=docs,slabs=not args.individual_allocations,prior_seconds=args.prior_seconds,
             deferred=args.defer_directory,last_state=args.last_state,
             raw_dense_cache_each=next(r["cache_bytes"] for r in rows if r.get("arm")=="dense"))
        reason=None
        outputs={}
        stream=LastState()
        if args.last_state:
            test=inputs[0][:512]
            at=torch.arange(len(test),device=args.device)
            with patch.object(source,"eager_attention_forward",fused):
                ref=real_row_refresh.two_prompt_states(model,test,at)[-1]
                actual=stream(model,test,at)[0]
            difference=float((ref-actual).abs().max())
            emit(kind="short_check",max_state=difference)
            if difference:
                emit(kind="complete",seconds=perf_counter()-tick,reason="fixed depth mismatch")
                return
            del ref,actual
        for compact in ((True,False) if args.last_state else (False,True)):
            start=perf_counter()
            try:
                with patch.object(real_row_refresh,"two_prompt_states",stream if args.last_state else real_row_refresh.two_prompt_states):
                    outputs[compact]=group(model,source,inputs,compact,base,emit,args.device,
                                           not args.individual_allocations,args.defer_directory)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                frames=[(Path(t.filename).name,t.name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)[-16:]]
                emit(kind="oom",compact=compact,message=str(exc).splitlines()[0][:400],layers=stream.location,
                     traceback=frames,**memory())
                reason="device allocation"
                break
            wall=perf_counter()-start
            emit(kind="group_complete",compact=compact,seconds=wall)
            if args.last_state and compact and wall>87:
                reason="compact group time"
                break
            if not args.last_state and not compact and wall+args.prior_seconds>(51 if args.defer_directory else 70):
                reason="dense group time"
                break
        if len(outputs)==2:
            a,b=outputs[False],outputs[True]
            err=float((a-b).abs().max())
            agree=int((a.argmax(-1)==b.argmax(-1)).sum())
            emit(kind="equal_width",max_logp=err,top_matches=agree,positions=2*STEPS)
            if err>.001 or agree!=2*STEPS:
                reason="same-batch storage mismatch"
        emit(kind="complete",seconds=perf_counter()-tick,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference"):
        p.add_argument(name,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    p.add_argument("--prior-seconds",type=float,default=0.)
    p.add_argument("--individual-allocations",action="store_true")
    p.add_argument("--defer-directory",action="store_true")
    p.add_argument("--last-state",action="store_true")
    main(p.parse_args())
