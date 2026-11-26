"""Build real shallow and multirate prompt caches with physically shared immutable prefixes."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from huginn_runtime import sync
from layer_history import REV, digest
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt
from prompt_transport import projected_pair
from request_budget import fused, prefill


GROUND = ("native","two","three","cut10","cut12")
SPARSE = (0,4,8,12,16,20)
ANCHORS = (0,8,16)
SCHEDULES = {
    "spread": (SPARSE, SPARSE),
    "ffn": ((), range(23)),
    "half": (ANCHORS, range(0,23,2)),
    "all": (ANCHORS, range(23)),
}


def prompt_sources(arm):
    if arm not in (*GROUND,*SCHEDULES):
        raise ValueError(f"unknown schedule {arm}")
    cut = {"cut10":10,"cut12":12}.get(arm)
    sources=[]
    for layer in range(24):
        if arm=="native":
            sources.append((0,1,2,3))
        elif arm=="two" or (cut is not None and layer>cut):
            sources.append((0,1,1,1))
        else:
            sources.append((0,1,2,2))
    return sources


class SharedPromptBank:
    """One immutable prefix per source, followed by a disjoint tail per logical consumer."""
    def __init__(self,prefix,capacity,sources):
        self.prefix,self.capacity,self.sources=prefix,capacity,sources
        self.cut=prefix-1
        self.tail=capacity-self.cut
        self.buffers=[None]*96
        self.offsets=[0]*96
        self.pos=self.cut

    def allocate_source(self,sample,depth,layer,component,length):
        return sample.new_empty((1,sample.shape[1],length,sample.shape[-1]))

    def store(self,depth,layer,key,value):
        consumers=[i for i,source in enumerate(self.sources[layer]) if source==depth]
        if not consumers or self.buffers[24*depth+layer] is not None:
            raise ValueError("unneeded or duplicate prefix write")
        length=self.cut+self.tail*len(consumers)
        pair=[]
        for component,x in enumerate((key,value)):
            storage=self.allocate_source(x,depth,layer,component,length)
            storage[:,:,:self.prefix].copy_(x)
            storage[:,:,self.prefix:].zero_()
            pair.append(storage)
        # Last consumer owns the canonical tail. At the dense final prompt word,
        # earlier consumers can use that slot as scratch before the final write.
        for index,consumer in enumerate(consumers):
            s=24*consumer+layer
            self.buffers[s]=pair
            self.offsets[s]=0 if index==len(consumers)-1 else self.tail*(1+index)

    def update(self,key,value,layer_idx,cache_kwargs):
        pair=self.buffers[layer_idx]
        off=self.offsets[layer_idx]
        at=self.pos+off
        if self.pos<self.cut or self.pos>=self.capacity:
            raise ValueError("write outside append region")
        for dest,x in zip(pair,(key,value),strict=True):
            dest[:,:,at:at+1].copy_(x)
            if self.pos==self.cut and off:
                dest[:,:,self.pos:self.pos+1].copy_(x)
        if self.pos==self.cut:
            return tuple(t[:,:,:self.capacity] for t in pair)
        return pair

    def store_refresh(self,layer,rows,key,value):
        self.store(2,layer,*(t[:,:,:self.prefix] for t in self.buffers[24+layer]))
        mixed=self.buffers[48+layer]
        for dest,current in zip(mixed,(key,value),strict=True):
            dest.index_copy_(2,rows,current)
        return tuple(t[:,:,:self.prefix] for t in mixed)

    def get_seq_length(self,layer_idx=0):
        return self.pos

    def bytes(self):
        unique={id(t):t for pair in self.buffers for t in pair}
        return sum(t.numel()*t.element_size() for t in unique.values())


class SharedPromptReader(SharedReader):
    def __init__(self,bank,model,device):
        first=SimpleNamespace(prefix=bank.prefix,buffers=bank.buffers[:24])
        super().__init__("shared4096",BlockMeans(first,keys_only=True),None,bank.capacity,
                         model.config.num_attention_heads,device)
        self.bank=bank

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        offset=self.bank.offsets[self.count]
        if not offset:
            return super().__call__(module,q,k,v,mask,scaling,**kwargs)
        layer=module.layer_idx
        logical=self.selected[layer]
        self.selected[layer]=torch.where(logical>=self.bank.cut,logical+offset,logical)
        try:
            return super().__call__(module,q,k,v,mask,scaling,**kwargs)
        finally:
            self.selected[layer]=logical


def address_check():
    for arm in ("two","three","cut10","native"):
        source=prompt_sources(arm)
        bank=SharedPromptBank(5,9,source)
        for layer in (3,17):
            for s in set(source[layer]):
                a=torch.arange(5).reshape(1,1,5,1).float()+s*100
                bank.store(s,layer,a,-a)
            for pos in range(4,9):
                bank.pos=pos
                for depth in range(4):
                    slot=24*depth+layer
                    x=torch.tensor([[[[depth*10.+pos]]]])
                    actual=bank.update(x,-x,slot,{})
                    if pos==4 and actual[0][0,0,pos,0]!=x.item():
                        raise ValueError("incorrect dense final word")
                for depth in range(4):
                    slot=24*depth+layer
                    logical=torch.arange(pos+1)
                    phys=logical+(logical>=bank.cut)*bank.offsets[slot]
                    expected=torch.where(logical<4,logical+source[layer][depth]*100,logical+depth*10)
                    k,v=bank.buffers[slot]
                    if not torch.equal(k[0,0,phys,0],expected.float()) or not torch.equal(v[0,0,phys,0],-expected.float()):
                        raise ValueError("physical sharing changed committed history")


def build(model,source,ids,capacity,arm):
    bank=SharedPromptBank(len(ids),capacity,prompt_sources(arm))
    loops={"native":4,"three":3}.get(arm,2)
    cheap=arm in SCHEDULES
    att,ff=SCHEDULES.get(arm,((),()))
    old_attention,old_ffn={},{}
    handles=[]
    def save_once(target,layer):
        visits=0
        def hook(module,inputs,output):
            nonlocal visits
            visits+=1
            if visits==2:
                target[layer]=output.detach()
        return hook
    if cheap:
        for l,module in enumerate(model.model.layers[:23]):
            if l not in att:
                handles.append(module.input_layernorm_2.register_forward_hook(save_once(old_attention,l)))
            if l not in ff:
                handles.append(module.post_attention_layernorm_2.register_forward_hook(save_once(old_ffn,l)))

    count=0
    def remember(module,q,k,v,mask,scaling,**kwargs):
        nonlocal count
        depth,layer=divmod(count,24)
        if layer!=module.layer_idx:
            raise ValueError("invalid prefix order")
        bank.store(depth,layer,k,v)
        count+=1
        return fused(module,q,k,v,mask,scaling,**kwargs)
    try:
        with patch.object(model.model,"total_ut_steps",loops),patch.object(source,"eager_attention_forward",remember):
            _,states,_=model.model(input_ids=ids[None],attention_mask={"full_attention":None},use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if count!=24*loops:
        raise ValueError("incomplete native prefix")
    h=states[-1]
    del states
    first=None
    if arm=="native":
        first=model.lm_head(h[0,-1:])[0].float().log_softmax(-1)
    if arm.startswith("cut") or cheap:
        cut={"cut10":10,"cut12":12}.get(arm,23)
        at=torch.arange(len(ids),device=ids.device)
        rotary=model.model.rotary_emb(h,at[None])
        def capture(module,q,k,v,mask,scaling,**kwargs):
            bank.store(2,module.layer_idx,k,v)
            return fused(module,q,k,v,mask,scaling,**kwargs)
        with patch.object(source,"eager_attention_forward",capture):
            for l,module in enumerate(model.model.layers):
                if l==cut:
                    k,v=projected_pair(module,h,rotary,source)
                    bank.store(2,l,k,v)
                    break
                if not cheap or (l in att and l in ff):
                    h=module(h,attention_mask=None,position_ids=at[None],cache_position=at,
                             position_embeddings=rotary,current_ut=2)
                    continue
                k,v=projected_pair(module,h,rotary,source)
                bank.store(2,l,k,v)
                h=h+old_attention.pop(l)
                if l in ff:
                    f=module.mlp(module.post_attention_layernorm(h))
                    h=h+module.post_attention_layernorm_2(f)
                    del f
                else:
                    h=h+old_ffn.pop(l)
    if any(v is None for v in bank.buffers) or old_attention or old_ffn:
        raise ValueError("incomplete prefix or unused recorded state")
    return bank,first


def run_request(model,source,ids,prefix,arm,device,greedy=False):
    positions=torch.arange(len(ids),device=device)
    torch.musa.empty_cache()
    torch.musa.reset_peak_memory_stats()
    sync(device)
    tick=perf_counter()
    bank,fused_first=build(model,source,ids[:prefix],len(ids),arm)
    sync(device)
    built=perf_counter()
    if greedy and fused_first is not None:
        first=fused_first.cpu()
    else:
        first=last_prompt(model,source,bank,ids)
    sync(device)
    first_ready=perf_counter()
    reader=SharedPromptReader(bank,model,device)
    sync(device)
    directory_ready=perf_counter()
    current=first.argmax().to(device).reshape(1,1) if greedy else None
    outputs=[first]
    ms=[]
    with patch.object(source,"eager_attention_forward",reader):
        for j in range(len(ids)-prefix-1):
            if greedy and int(current)==model.config.eos_token_id:
                break
            pos=prefix+j
            step=perf_counter()
            bank.pos=pos
            reader.begin(pos)
            inputs=current if greedy else ids[pos:pos+1][None]
            logits=decode(model,bank,inputs,positions[pos:pos+1],4)
            if reader.count!=96:
                raise ValueError("incomplete real decoder")
            if greedy:
                current=logits.argmax().reshape(1,1)
            outputs.append(logits.float().log_softmax(-1).cpu())
            sync(device)
            ms.append((perf_counter()-step)*1000)
    end=perf_counter()
    debug=first_ready-built if fused_first is not None and not greedy else 0.
    timing=dict(build_s=built-tick,first_s=first_ready-built,validation_only_s=debug,
                directory_s=directory_ready-first_ready,decode_s=end-directory_ready,total_s=end-tick-debug,
                cache_bytes=bank.bytes(),peak_bytes=torch.musa.max_memory_allocated(),ms=ms)
    if fused_first is not None:
        p=fused_first.cpu()
        timing["first_replay_kl"]=float((p.exp()*(p-first)).sum())
    return torch.stack(outputs),timing


def quality(outputs,teacher,labels):
    kl=(teacher.exp()*(teacher-outputs)).sum(-1)
    nll=-outputs.gather(-1,labels[:,None]).flatten()
    target=-teacher.gather(-1,labels[:,None]).flatten()
    return dict(kl=float(kl[1:].double().mean()),nll_excess=float((nll-target)[1:].double().mean()),
                token_kl=kl.tolist(),nll=nll.tolist(),top=outputs.argmax(-1).tolist())


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    address_check()
    control=read(args.reference)
    if control[0]["revision"]!=REV:
        raise ValueError("different model")
    documents={r["name"]:r for r in control if r["kind"]=="document"}
    previous={(r["i"],r["arm"]):[] for r in control if r["kind"]=="token"}
    for row in (r for r in control if r["kind"]=="token"):
        previous[row["i"],row["arm"]].append(row)
    model,tok,source=load_ouro(args.ouro,args.device)
    prefix=control[0]["prefix"]
    arms=["native","two","cut10","spread","ffn","cut12","half","all","three"]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,address_check=True)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            doc=documents[name]
            if doc["token_sha256"]!=digest(cpu) or doc["char_offset"]!=offset:
                raise ValueError("different prompt")
            ids=cpu.to(args.device)
            if i==0:
                small,_=prefill(model,source,ids[:1024],1088,"musa_flash",1)
                del small
            tick=perf_counter()
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,
                  arms=arms,labels=cpu[prefix:].tolist())
            results={}
            for arm in arms:
                outputs,timing=run_request(model,source,ids,prefix,arm,args.device)
                if arm=="native":
                    teacher=outputs
                metric=quality(outputs,teacher,cpu[prefix:])
                compare=None
                if (i,arm) in previous:
                    prior=previous[i,arm]
                    compare=dict(nll_max=max(abs(r["nll"]-m) for r,m in zip(prior,metric["nll"],strict=True)),
                                 differing_top=sum(r["top"]!=y for r,y in zip(prior,metric["top"],strict=True)),
                                 kl_diff=abs(sum(r["kl"] for r in prior[1:])/63-metric["kl"]))
                    nll_diff=abs(sum(r["nll"]-m for r,m in zip(prior[1:],metric["nll"][1:],strict=True))/63)
                    compare["mean_nll_diff"]=nll_diff
                    if compare["kl_diff"]>.001 or nll_diff>.001:
                        raise ValueError(f"unmatched original control {arm}: {compare}")
                write(kind="arm",i=i,arm=arm,**timing,**metric,reference=compare)
                results[arm]=dict(kl=metric["kl"],ne=metric["nll_excess"],time=timing["total_s"])
                print(i,arm,round(metric["kl"],5),round(timing["total_s"],3),round(perf_counter()-tick,1),flush=True)
            elapsed=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            if i==0:
                viable=[a for a in SCHEDULES if results[a]["kl"]<=.02 and results[a]["ne"]<=.05]
                choices=[min(SCHEDULES,key=lambda a:results[a]["kl"])]
                if viable:
                    choices.append(min(viable,key=lambda a:results[a]["time"]))
                arms=["native","three","cut12",*dict.fromkeys(choices),"cut10","two"]
                write(kind="decision",stop=elapsed>185,second=arms)
                if elapsed>185:
                    break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
