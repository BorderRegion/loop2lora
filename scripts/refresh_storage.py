"""Keep one physical BF16 copy of each unchanged recurrent prompt row."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers

import real_row_refresh
import recurrent_prefill
from block_replacement import KEEP
from coalesced_refresh import Execution
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from recurrent_prefill import SharedPromptBank, SharedPromptReader, prompt_sources, run_request


class CompactBank(SharedPromptBank):
    def __init__(self, prefix, capacity, sources, active=KEEP):
        super().__init__(prefix,capacity,sources)
        if sources!=prompt_sources("three") or not 1<=active<=prefix:
            raise ValueError("requires two ordinary passes and one partial refresh")
        self.changed = active-1  # The final prompt position belongs to the writable suffix.
        self.maps = None

    def tail_start(self,depth):
        return self.cut+self.changed+(depth-1)*self.tail

    def store(self,depth,layer,key,value):
        if depth==0:
            return super().store(depth,layer,key,value)
        if depth!=1 or self.buffers[24+layer] is not None:
            raise ValueError("unexpected immutable shallow source")
        pair = []
        for component,x in enumerate((key,value)):
            pool = self.allocate_source(x,depth,layer,component,self.tail_start(4))
            pool[:,:,:self.cut].copy_(x[:,:,:self.cut])
            pool[:,:,self.tail_start(1):].zero_()
            pool[:,:,self.tail_start(1)].copy_(x[:,:,self.cut])
            pair.append(pool)
        for consumer in (1,2,3):
            self.buffers[24*consumer+layer] = pair

    def set_maps(self,rows):
        if (len(rows)!=self.changed+1 or int(rows[-1])!=self.cut or
                (len(rows)>1 and not bool(torch.all(rows[1:]>rows[:-1]))) or int(rows[0])<0):
            raise ValueError("requires ordered selected positions including the last prompt word")
        at = torch.arange(self.capacity,device=rows.device)
        self.maps = {}
        for depth in (1,2,3):
            physical = at.clone()
            if depth in (2,3):
                physical[rows[:-1]] = self.cut+at[:self.changed]
            physical[self.cut:] += self.tail_start(depth)-self.cut
            self.maps[depth] = physical

    def store_refresh(self,layer,rows,key,value):
        if self.maps is None:
            self.set_maps(rows)
        dense = []
        for pool,x in zip(self.buffers[24+layer],(key,value),strict=True):
            full = x.new_empty((1,x.shape[1],self.prefix,x.shape[-1]))
            full[:,:,:self.cut].copy_(pool[:,:,:self.cut])
            full.index_copy_(2,rows,x)
            pool[:,:,self.cut:self.cut+self.changed].copy_(x[:,:,:-1])
            for depth in (2,3):
                pool[:,:,self.tail_start(depth)].copy_(x[:,:,-1])
            dense.append(full)
        return tuple(dense)

    def update(self,key,value,layer_idx,cache_kwargs):
        depth = layer_idx//24
        if depth==0:
            return super().update(key,value,layer_idx,cache_kwargs)
        if not self.cut<=self.pos<self.capacity:
            raise ValueError("outside live suffix")
        at = self.tail_start(depth)+self.pos-self.cut
        pair = self.buffers[layer_idx]
        for pool,x in zip(pair,(key,value),strict=True):
            pool[:,:,at:at+1].copy_(x)
        if self.pos==self.cut:
            return tuple(t.index_select(2,self.maps[depth]) for t in pair)
        return pair

    def bytes(self):
        return super().bytes()+sum(x.numel()*x.element_size() for x in self.maps.values())


class CompactReader(SharedReader):
    def __init__(self,bank,model,device):
        first = SimpleNamespace(prefix=bank.prefix,buffers=bank.buffers[:24])
        super().__init__("shared4096",BlockMeans(first,keys_only=True),None,bank.capacity,
                         model.config.num_attention_heads,device)
        self.bank=bank

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        depth,layer = divmod(self.count,24)
        if depth==0:
            return super().__call__(module,q,k,v,mask,scaling,**kwargs)
        logical = self.selected[layer]
        self.selected[layer] = self.bank.maps[depth][logical]
        try:
            return super().__call__(module,q,k,v,mask,scaling,**kwargs)
        finally:
            self.selected[layer] = logical


def check_storage():
    n, capacity = 16, 21
    rows = torch.tensor([0,4,6,15])
    full = SharedPromptBank(n,capacity,prompt_sources("three"))
    comp = CompactBank(n,capacity,prompt_sources("three"),len(rows))
    for l in range(24):
        for depth in (0,1):
            k = torch.arange(n*3).reshape(1,1,n,3)+1000*l+100000*depth
            for bank in (full,comp):
                bank.store(depth,l,k,-k-1)
        key = k.index_select(2,rows)+200000
        a = full.store_refresh(l,rows,key,-key-1)
        b = comp.store_refresh(l,rows,key,-key-1)
        if any(not torch.equal(x,y) for x,y in zip(a,b,strict=True)):
            raise ValueError("dense transient differs")
    for pos in range(n-1,capacity):
        full.pos = comp.pos = pos
        for slot in range(96):
            x = torch.full((1,1,1,3),slot*100+pos)
            a = full.update(x,-x-1,slot,{})
            b = comp.update(x,-x-1,slot,{})
            if pos==n-1 and any(not torch.equal(u[:,:,:n],v[:,:,:n]) for u,v in zip(a,b,strict=True)):
                raise ValueError("dense final prompt word differs")
        ids = torch.arange(pos+1)
        for slot in range(96):
            depth = slot//24
            a = ids+(ids>=full.cut)*full.offsets[slot]
            b = comp.maps[depth][ids] if depth else ids
            for u,v in zip(full.buffers[slot],comp.buffers[slot],strict=True):
                if not torch.equal(u.index_select(2,a),v.index_select(2,b)):
                    raise ValueError("physical sharing corrupted a logical cache address")


def execute(model, source, ids, prefix, device, compact):
    engine = Execution(device,None)
    bank = CompactBank if compact else SharedPromptBank
    reader = CompactReader if compact else SharedPromptReader
    with (patch.object(real_row_refresh,"SharedPromptBank",bank),
          patch.object(recurrent_prefill,"SharedPromptReader",reader),
          patch.object(recurrent_prefill,"build",engine)):
        lp,timing = run_request(model,source,ids,prefix,"fixed",device)
    return lp,timing,engine.last["block_ids"]


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    check_storage()
    if args.check:
        print("all logical prompt and decode addresses match; disjoint tails verified")
        return
    prior = read(args.reference)
    if prior[0]["revision"]!=REV or json.loads(args.panel.read_text())["seed"]!=76001:
        raise ValueError("different E083 reference")
    docs = {r["i"]:r for r in prior if r["kind"]=="document"}
    old = {r["i"]:r for r in prior if r["kind"]=="arm" and r["arm"]=="fixed"}
    model,tok,source = load_ouro(args.ouro,args.device)
    prefix = prior[0]["prefix"]
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,torch=str(torch.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name(),prefix=prefix,active=KEEP)
        reason = None
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=3)):
            tick = perf_counter()
            if (name,offset,digest(cpu))!=(docs[i]["name"],docs[i]["char_offset"],docs[i]["token_sha256"]):
                raise ValueError("changed held-out document")
            ids = cpu.to(args.device)
            emit(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset)
            if i==0:
                for compact in (False,True):
                    _,timing,_ = execute(model,source,ids,prefix,args.device,compact)
                    emit(kind="warmup",i=i,compact=compact,seconds=timing["total_s"])
            outputs={}
            for compact in ((False,True) if i!=1 else (True,False)):
                lp,timing,blocks = execute(model,source,ids,prefix,args.device,compact)
                label = "compact" if compact else "dense"
                outputs[label] = lp
                nll = -lp.gather(-1,cpu[prefix:,None]).flatten()
                if (blocks!=old[i]["refresh"]["block_ids"] or list(lp.argmax(-1).tolist())!=old[i]["top"]
                        or max(abs(x-y) for x,y in zip(nll.tolist(),old[i]["nll"],strict=True))>.02):
                    raise ValueError("fixed E083 selection or outputs changed")
                emit(kind="arm",i=i,arm=label,block_ids=blocks,top=lp.argmax(-1).tolist(),nll=nll.tolist(),**timing)
                print(i,label,round(timing["total_s"],3),timing["cache_bytes"],flush=True)
            a,b = outputs["dense"],outputs["compact"]
            diff = (a-b).abs().amax(-1)
            kls = (a.exp()*(a-b)).sum(-1)
            matched = int((a.argmax(-1)==b.argmax(-1)).sum())
            elapsed = perf_counter()-tick
            emit(kind="compare",i=i,seconds=elapsed,max_logp=diff.tolist(),kl=kls.tolist(),top_matches=matched)
            if matched!=64 or float(diff.max())>.001:
                reason="distribution mismatch"
            elif i==0 and elapsed>94 or i==1 and perf_counter()-start>145:
                reason="time limit"
            if reason:
                break
        emit(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference"):
        p.add_argument(name,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
