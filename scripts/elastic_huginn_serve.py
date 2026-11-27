"""Huginn CDB and shallow wavefronts with native-shaped arithmetic and real request-local KV."""

import argparse
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_ouro_bucket import capture
from elastic_ouro_reference import tensor_sha
from elastic_ouro_serve import Lane
from elastic_trace_prompts import token_sha
from huginn_runtime import load_model, step


@dataclass
class Token:
    pos: int
    depth: int
    hidden: torch.Tensor
    embed: torch.Tensor
    guess: int | None = None


class Arena:
    def __init__(self,model,depth,capacities):
        tr=model.transformer
        self.pre,self.core,self.coda=len(tr.prelude),len(tr.core_block),len(tr.coda)
        self.visits=list(range(self.pre+depth*self.core))+[-1-i for i in range(self.coda)]
        self.cap=capacities
        self.depth=depth
        self.offset=[]
        total=0
        for cap in capacities:
            self.offset.append(total)
            total+=cap*len(self.visits)
        cfg=model.config
        self.k=tr.wte.weight.new_empty(total,cfg.num_key_value_heads,cfg.n_embd//cfg.num_attention_heads)
        self.v=torch.empty_like(self.k)

    def base(self,slot,visit):
        if visit<0:
            visit=len(self.visits)+visit
        return self.offset[slot]+self.cap[slot]*visit

    def seed(self,slot,cache,length):
        if set(self.visits)!=set(cache.key_cache):
            raise ValueError("incomplete native full-depth prefix")
        for visit in self.visits:
            address=self.base(slot,visit)
            for pool,source in ((self.k,cache.key_cache),(self.v,cache.value_cache)):
                pool[address:address+length].copy_(torch.stack([source[visit][p][0] for p in range(length)]))

    def digest(self,slot,pos):
        pieces=[pool[self.base(slot,v)+pos] for v in self.visits for pool in (self.k,self.v)]
        return tensor_sha(torch.stack(pieces))


class View:
    def __init__(self,arena,bases,columns,real):
        self.arena,self.bases,self.columns,self.real=arena,bases,columns,real
        self.layer=0

    def update(self,k,v,idx):
        addresses=self.bases[self.layer]+self.columns
        self.layer+=1
        histories=[]
        for pool,value in ((self.arena.k,k),(self.arena.v,v)):
            if self.real:
                pool.index_copy_(0,addresses[-1:],value[0].transpose(0,1))
            histories.append(pool.index_select(0,addresses).transpose(0,1)[None].contiguous())
        return tuple(histories)


class Program:
    def __init__(self,model,arena,phase,lengths,active):
        self.model,self.arena,self.phase=model,arena,phase
        w=len(lengths)
        d=model.config.n_embd
        tr=model.transformer
        dev=tr.wte.weight.device
        self.cols=[torch.arange(n,device=dev) for n in lengths]
        self.ids=torch.zeros((w,1),device=dev,dtype=torch.long)
        self.x=tr.wte.weight.new_zeros(w,1,d)
        self.e=torch.zeros_like(self.x)
        self.out=(torch.zeros((w,1,model.lm_head.out_features),device=dev,dtype=torch.float32)
                  if phase=="coda" else torch.zeros_like(self.x))
        count={"pre":arena.pre,"core":arena.core,"coda":arena.coda}[phase]
        self.bases=torch.zeros((w,count),device=dev,dtype=torch.long)

        def operation():
            results=[]
            for i,columns in enumerate(self.cols):
                pos=columns[-1:]
                bank=View(arena,self.bases[i],columns,i<active)
                freq=model.freqs_cis.index_select(1,pos)
                if phase=="pre":
                    h=tr.wte(self.ids[i:i+1])
                    if model.emb_scale!=1:
                        h=h*model.emb_scale
                    # The official forward sets its attention mask to None.
                    for j,block in enumerate(tr.prelude):
                        h=block(h,freq,torch.tensor(j,dtype=torch.long),None,bank)
                elif phase=="core":
                    h=step(model,self.x[i:i+1],self.e[i:i+1],freq,1,bank)
                else:
                    h=model.predict_from_latents(self.x[i:i+1],cache_position=pos,past_key_values=bank).logits
                if bank.layer!=count:
                    raise ValueError("unexpected number of native KV updates")
                results.append(h)
            torch.cat(results,out=self.out)
        self.graph,self.capture_ms=capture(operation)

    def run(self,jobs,active):
        a=self.arena
        bases=[]
        for slot,visit,pos,x,e in jobs:
            if not 0<=pos<a.cap[slot]:
                raise ValueError("KV address beyond the admitted request")
            if self.phase=="pre":
                sites=range(a.pre)
            elif self.phase=="core":
                first=a.pre+visit*a.core
                sites=range(first,first+a.core)
            else:
                sites=range(-1,-a.coda-1,-1)
            bases.append([a.base(slot,s) for s in sites])
        self.bases.copy_(torch.tensor(bases,device=self.bases.device))
        if self.phase=="pre":
            self.ids.copy_(torch.tensor([[x] for _,_,_,x,_ in jobs],device=self.ids.device))
        else:
            torch.cat([x for _,_,_,x,_ in jobs],out=self.x)
            if self.phase=="core":
                torch.cat([e for _,_,_,_,e in jobs],out=self.e)
        self.graph.replay()
        return list(self.out[:active].clone().split(1))


class Programs:
    def __init__(self,model,arena):
        self.model,self.arena=model,arena
        self.graphs=OrderedDict()
        self.cold_ms=0.

    def run(self,phase,jobs):
        result=[]
        for left in range(0,len(jobs),32):
            group=jobs[left:left+32]
            active=len(group)
            width=next(w for w in (1,2,4,8,16,24,32) if w>=active)
            padded=group+[group[0]]*(width-active)
            lengths=tuple(j[2]+1 for j in padded)
            key=phase,active,lengths
            if key not in self.graphs:
                if len(self.graphs)>=12:
                    torch.musa.synchronize()
                    self.graphs.popitem(last=False)
                prog=Program(self.model,self.arena,phase,lengths,active)
                self.graphs[key]=prog
                self.cold_ms+=prog.capture_ms
            self.graphs.move_to_end(key)
            result.extend(self.graphs[key].run(padded,active))
        return result


def reference(model,row,ids,depth,limit,arena,slot):
    src=import_module(type(model).__module__)
    cache=src.HuginnDynamicCache(lookup_strategy="full")
    cfg=deepcopy(model.generation_config)
    cfg.do_sample=False
    cfg.use_cache=True
    cfg.max_new_tokens=1
    x=torch.tensor([ids],device="musa")
    torch.manual_seed(row["seed"])
    torch.musa.manual_seed(row["seed"])
    before=perf_counter_ns()
    seq=model.generate(input_ids=x,past_key_values=cache,num_steps=depth,generation_config=cfg)
    first=int(seq[0,-1])
    prefill_ms=(perf_counter_ns()-before)/1e6
    rng=torch.musa.get_rng_state().clone()
    arena.seed(slot,cache,len(ids))
    limit=min(limit,row["output_budget"])
    eos=cfg.eos_token_id if isinstance(cfg.eos_token_id,list) else [cfg.eos_token_id]
    words=[first]
    logits,kv=[],[]
    if first not in eos and limit>1:
        cfg.max_new_tokens=limit-1
        torch.musa.set_rng_state(rng)
        gold=model.generate(input_ids=seq,past_key_values=cache,num_steps=depth,generation_config=cfg,
                            return_dict_in_generate=True,output_logits=True)
        words=gold.sequences[0,len(ids):].tolist()
        logits=[tensor_sha(t.float()) for t in gold.logits]
        for p in range(len(ids),len(ids)+len(words)-1):
            kv.append(tensor_sha(torch.stack([table[v][p][0] for v in arena.visits
                                              for table in (cache.key_cache,cache.value_cache)])))
    return dict(row=row["row"],first=first,length=len(ids),limit=limit,rng=rng,words=words,
                logits=logits,kv=kv,eos=set(eos),prefill_ms=prefill_ms)


def serve(model,plans,cohort,depth,proposal,window,audit,emit):
    lanes=[Lane(i,info,window) for i,info in enumerate(cohort)]
    torch.musa.synchronize()
    start=perf_counter_ns()
    capture_start=plans.cold_ms
    noises=[]
    shape=model.transformer.wte.weight.new_empty(1,1,model.config.n_embd)
    for info in cohort:
        torch.musa.set_rng_state(info["rng"])
        noises.append([model.initialize_state(shape) for _ in range(info["limit"]-1)])
    ticks=[]
    wrong=[]
    while any(len(l.words)<l.info["limit"] and l.words[-1] not in l.info["eos"] for l in lanes):
        new=[]
        for l in lanes:
            count=l.tail-l.head
            prev=l.ring[(l.tail-1)%len(l.ring)] if count else None
            word=prev.guess if prev else l.words[-1]
            if (len(l.words)+count<l.info["limit"] and l.words[-1] not in l.info["eos"]
                    and count<window+1 and word is not None and word not in l.info["eos"]):
                pos=l.info["length"]+len(l.words)-1+count
                new.append((l.slot,0,pos,word,None))
        for job,embed in zip(new,plans.run("pre",new),strict=True):
            slot,_,pos,_,_=job
            l=lanes[slot]
            n=Token(pos,0,noises[slot][pos-l.info["length"]],embed)
            l.ring[l.tail%len(l.ring)]=n
            l.tail+=1
        live=[(l,n) for l in lanes for n in l.active()]
        if not live:
            raise ValueError("no ready true visit")
        for l in lanes:
            active=l.active()
            if any(p.depth<=n.depth for p,n in zip(active,active[1:])):
                raise ValueError("unfinished causal predecessor")
        jobs=[(l.slot,n.depth,n.pos,n.hidden,n.embed) for l,n in live]
        for (l,n),h in zip(live,plans.run("core",jobs),strict=True):
            n.hidden=h
            n.depth+=1
            l.work+=1
        decisions=[]
        # Root-first decisions make target coda updates visible to following proposals.
        for terminal in (True,False):
            read=[(l,n) for l,n in live if l.head<=n.pos-l.info["length"]<l.tail and
                  (n.depth==depth if terminal else window and n.depth==proposal)]
            direct=[(l.slot,n.depth,n.pos,n.hidden,None) for l,n in read]
            for (l,n),out in zip(read,plans.run("coda",direct),strict=True):
                scores=out[:,-1]
                word=int(scores.argmax(-1))
                if not terminal:
                    n.guess=word
                    continue
                clock=(perf_counter_ns()-start)/1e6
                idx=len(l.words)
                l.commit(n,word,None,clock)
                decisions.append((l.slot,n.pos,word,n.guess))
                if audit:
                    calculated=(tensor_sha(scores),plans.arena.digest(l.slot,n.pos))
                    expected=(l.info["logits"][idx-1],l.info["kv"][idx-1])
                    if calculated!=expected or word!=l.info["words"][idx]:
                        wrong.append(dict(row=l.info["row"],position=n.pos,word=word,
                                          expected_word=l.info["words"][idx],got=calculated,expected=expected))
        ticks.append(dict(rows=[[slot,d,p] for slot,d,p,_,_ in jobs],commits=decisions))
        if wrong:
            break
    torch.musa.synchronize()
    ms=(perf_counter_ns()-start)/1e6
    users=[dict(row=l.info["row"],words=l.words,words_match=l.words==l.info["words"],
                itl_ms=[b-a for a,b in zip(l.receipts,l.receipts[1:])],discarded_core_rows=l.waste,
                accepted=l.accepted,rejected=l.rejected) for l in lanes]
    emit(kind="arm",proposal_depth=proposal,window=window,audit=audit,elapsed_ms=ms,
         capture_ms=plans.cold_ms-capture_start,failures=wrong,lanes=users,ticks=ticks)
    if wrong or not all(l["words_match"] for l in users):
        raise ValueError("Huginn suffix differs from official continuation")


@torch.inference_mode()
def main(args):
    import torch_musa
    model,_=load_model(args.model_dir,"musa")
    if model.config.test_time_noise or model.training or not 0<args.proposal<args.depth:
        raise ValueError("unregistered Huginn configuration")
    if hasattr(torch.musa,"set_per_process_memory_fraction"):
        torch.musa.set_per_process_memory_fraction(42*2**30/torch.musa.get_device_properties(0).total_memory)
    manifest=json.loads(args.manifest.read_bytes())
    raw=args.tokens.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest["token_cache_sha256"]:
        raise ValueError("wrong native inputs")
    ids=json.loads(raw)
    rows=sorted((r for r in manifest["requests"] if r["split"]=="development" and r["huginn_depth"]==args.depth),
                key=lambda r:(abs(r["models"]["huginn"]["tokens"]-args.length),r["row"]))[:args.concurrency]
    capacities=[r["models"]["huginn"]["tokens"]+min(args.limit,r["output_budget"]) for r in rows]
    with args.output.open("x",buffering=1) as out:
        def emit(**record):
            out.write(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup",model="huginn",depth=args.depth,device=torch.musa.get_device_name(0),
             torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),rows=[r["row"] for r in rows],
             capacities=capacities,manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
             scope="greedy closed cohorts from shared native prefix; true per-request recurrence noise and coda KV")
        arena=Arena(model,args.depth,capacities)
        plans=Programs(model,arena)
        cohort=[]
        for i,r in enumerate(rows):
            seq=ids[str(r["row"])]["huginn"]
            if token_sha(seq)!=r["models"]["huginn"]["sha256"]:
                raise ValueError("wrong Huginn tokenizer")
            cohort.append(reference(model,r,seq,args.depth,args.limit,arena,i))
        emit(kind="references",gold=[{k:x[k] for k in ("row","length","words","logits","kv","prefill_ms")}
                                    for x in cohort])
        for audit in (True,False):
            for w in (0,args.window):
                serve(model,plans,cohort,args.depth,args.proposal,w,audit,emit)
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("model_dir","manifest","tokens","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--depth",type=int,default=16)
    p.add_argument("--proposal",type=int,default=4)
    p.add_argument("--window",type=int,default=2)
    p.add_argument("--concurrency",type=int,default=1)
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--limit",type=int,default=8)
    main(p.parse_args())
