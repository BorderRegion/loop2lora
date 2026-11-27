"""Serve independently arriving, mixed-depth Ouro requests and verify each actual prefill continuation."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_native_open import TimedArrivals
from elastic_ouro_bucket import OuroBucket, OuroStore
from elastic_ouro_reference import Deliveries, fresh_cache, tensor_sha
from elastic_ouro_serve import draw
from elastic_pack_service import Cell, PackedRequest, execute_tick
from elastic_slo_native import generate
from elastic_slot_allocation import SlotAllocator
from elastic_slot_prices import SlotPrices
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


@dataclass
class Offer:
    row: dict
    ids: list
    arrival: int
    due: int
    itl: int
    prefill_cost: int
    native_itl: int


@dataclass
class Stream:
    offer: Offer
    slot: int
    depth: int
    words: list
    delivery: list
    initial_rng: object
    rng: object
    visit: int = 0
    hidden: object = None
    logits: list = field(default_factory=list)
    archived: list | None = None
    hypothesis: PackedRequest | None = None

    @property
    def length(self):
        return len(self.offer.ids)


def options(model, row, count):
    cfg=deepcopy(model.generation_config)
    cfg.max_new_tokens=count
    cfg.do_sample=row["mode"]=="sampling"
    cfg.use_cache=True
    if cfg.do_sample:
        cfg.temperature,cfg.top_p,cfg.top_k=.8,.95,0
    if cfg.pad_token_id is None:
        cfg.pad_token_id=cfg.eos_token_id[0] if isinstance(cfg.eos_token_id,list) else cfg.eos_token_id
    return cfg


def install(model, store, offer, slot, prefill_layers=0, between_layers=None):
    row=offer.row
    depth=row["ouro_depth"]
    model.config.total_ut_steps=model.model.total_ut_steps=depth
    cache=fresh_cache(depth,store.layers)
    cfg=options(model,row,1)
    ids=torch.tensor([offer.ids],device="musa")
    sink=Deliveries(offer.ids)
    torch.manual_seed(row["seed"])
    torch.musa.manual_seed(row["seed"])
    with ExitStack() as hooks:
        if between_layers is not None:
            for index,layer in enumerate(model.model.layers,1):
                if index % prefill_layers == 0 or index == store.layers:
                    def finished(mod, args, output, index=index):
                        between_layers(index)
                    hooks.callback(layer.register_forward_hook(finished).remove)
        model.generate(input_ids=ids,generation_config=cfg,past_key_values=cache,streamer=sink,
                       exit_at_step=depth-1,logits_to_keep=1)
    if len(sink.words)!=1:
        raise ValueError("native prefill failed to deliver one token")
    rng=torch.musa.get_rng_state().clone() if cfg.do_sample else None
    store.seed(slot,cache,len(offer.ids),depth)
    return Stream(offer,slot,depth,sink.words,sink.clock,rng,rng)


def history(stream, store):
    end=stream.length+len(stream.words)-1
    if stream.archived is not None:
        yield from stream.archived
        return
    for visit in range(stream.depth):
        for layer in range(store.layers):
            base=layer*store.stage_stride+store.base_offsets[stream.slot*store.depth+visit]
            yield tuple(bank[base:base+end].transpose(0,1)[None] for bank in (store.keys,store.values))


def verify(model,store,stream):
    row=stream.offer.row
    count=len(stream.words)-1
    if count==0:
        return dict(row=row["row"],suffix=0,matched=True,first_from_native_generate=True)
    model.config.total_ut_steps=model.model.total_ut_steps=stream.depth
    cache=fresh_cache(stream.depth,store.layers)
    for i,(k,v) in enumerate(history(stream,store)):
        cache.update(k[:,:,:stream.length].to("musa").contiguous(),
                     v[:,:,:stream.length].to("musa").contiguous(),i)
    if stream.initial_rng is not None:
        torch.musa.set_rng_state(stream.initial_rng)
    seq=torch.tensor([stream.offer.ids+stream.words[:1]],device="musa")
    out=model.generate(input_ids=seq,generation_config=options(model,row,count),past_key_values=cache,
                       return_dict_in_generate=True,output_logits=True,exit_at_step=stream.depth-1,logits_to_keep=1)
    words=out.sequences[0,stream.length:].tolist()
    logits=tensor_sha(torch.cat(stream.logits).float())
    gold_logits=tensor_sha(torch.cat(out.logits).float())
    observed,expected=hashlib.sha256(),hashlib.sha256()
    first=None
    for i,((k,v),layer) in enumerate(zip(history(stream,store),cache.layers,strict=True)):
        for part,actual,gold in (("K",k,layer.keys),("V",v,layer.values)):
            a=actual[:,:,stream.length:].detach().contiguous().view(torch.uint8).cpu()
            g=gold[:,:,stream.length:].detach().contiguous().view(torch.uint8).cpu()
            observed.update(a.numpy())
            expected.update(g.numpy())
            if not torch.equal(a,g):
                common=min(a.size(2),g.size(2))
                changed=(a[:,:,:common]!=g[:,:,:common]).any(dim=3).any(dim=1).flatten().nonzero()
                position=int(changed[0,0]) if len(changed) else common
                if first is None or position<first["suffix_position"]:
                    first=dict(suffix_position=position,visit=i//store.layers,layer=i%store.layers,part=part)
    return dict(row=row["row"],suffix=count,matched=words==stream.words and logits==gold_logits and first is None,
                words_match=words==stream.words,logits_sha=logits,native_logits_sha=gold_logits,
                kv_sha=observed.hexdigest(),native_kv_sha=expected.hexdigest(),first_kv_difference=first)


def decode_tick(model,source,store,programs,active,attention_layout):
    jobs=[]
    for stream in active:
        if stream.visit==0:
            inp=torch.tensor([[stream.words[-1]]],device="musa")
            stream.hidden=model.model.embed_tokens(inp)
        jobs.append((stream.slot,stream.visit,stream.length+len(stream.words)-1,stream.hidden))
    width=len(jobs)
    if width not in programs:
        programs[width]=OuroBucket(model,source,store,width,attention_layout=attention_layout)
    states=programs[width].run(jobs)
    for stream,state in zip(active,states,strict=True):
        stream.hidden=state
        stream.visit+=1
        if stream.visit==stream.depth:
            scores=model.lm_head(state)[:,-1]
            word,stream.rng=draw(scores,stream.offer.row["mode"],stream.rng)
            stream.delivery.append(perf_counter_ns())
            stream.words.append(word)
            stream.logits.append(scores)
            stream.visit=0
    return [[s,d,p] for s,d,p,_ in jobs]


def elastic_tick(model,source,store,programs,active,allocator,stops):
    prices=allocator.prices
    roots=len(active)
    length=prices.length(max(s.length+len(s.words) for s in active))
    base=prices.cost(length,roots,roots) if length is not None else None
    possible=base is not None and 100*prices.cost(length,roots,roots+1)<=105*base
    if not possible and all(s.hypothesis is None for s in active):
        work=decode_tick(model,source,store,programs,active,"native")
        return dict(work=work,allocation=dict(roots=roots,length_ceiling=length,base_ns=base,
                    estimated_ns=base,price_allows_expansion=False,optional=[],native_fast_path=True))
    for s in active:
        if s.hypothesis is None:
            info=dict(first=s.words[0],rng=s.rng,limit=s.offer.row["output_budget"],
                      mode=s.offer.row["mode"],row=s.offer.row["row"],itl_ns=s.offer.itl)
            lane=PackedRequest(s.slot,s.offer.ids,info,s.depth,stops)
            lane.words,lane.deliveries,lane.scores=s.words,s.delivery,s.logits
            lane.head=lane.tail=len(s.words)-1
            lane.front=[lane.head]*s.depth
            if s.visit:
                lane.cells[lane.head]=Cell(s.words[-1],s.rng,s.hidden)
                lane.tail+=1
                lane.front[:s.visit]=[lane.tail]*s.visit
            s.hypothesis=lane
    tasks,slots=allocator.choose([s.hypothesis for s in active],perf_counter_ns(),Cell)
    tick=execute_tick(model,source,store,programs,tasks,allocator.policy,"causal_block",slots,False,0)
    for s in active:
        lane=s.hypothesis
        s.rng=lane.rng
        s.visit=sum(end>lane.head for end in lane.front)
        s.hidden=lane.cells[lane.head].hidden if lane.head<lane.tail else None
    tick.pop("rows")
    tick.update(work=[[lane.slot,v,len(lane.ids)+i] for lane,v,i,_ in tasks],allocation=slots)
    return tick


def replay(model,source,store,programs,rows,tokens,table,args,emit,prices=None):
    stream=TimedArrivals(rows,args.scale)
    epoch=stream.epoch
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    waiting,finished=[],[]
    slots=[None]*store.slots
    previous=[None]*store.slots
    offers=rejected=passed=0
    quarter=rows[0]["quarter"]
    def event(kind,**fields):
        emit(kind=kind,quarter=quarter,**fields)
    def decoding():
        return [s for s in slots if s is not None and s.words[-1] not in eos
                and len(s.words)<s.offer.row["output_budget"]]
    allocator=SlotAllocator(prices,args.allocation) if prices is not None else None
    def dispatch(active):
        if allocator is None:
            return dict(work=decode_tick(model,source,store,programs,active,args.attention_layout))
        return elastic_tick(model,source,store,programs,active,allocator,eos)
    while offers<len(rows) or waiting or any(slots):
        for row,when in stream.receive(not waiting and not any(slots) and offers<len(rows)):
            rid=row["row"]
            ids=tokens[str(rid)]["ouro"]
            edge=next(e for e in (512,1024,2048,4096) if len(ids)<=e)
            cell=table[row["ouro_depth"],edge,row["slo"]]
            native=table[row["ouro_depth"],edge,"relaxed"]
            arrival=stream.ready[rid]
            waiting.append(Offer(row,ids,arrival,arrival+cell["ttft_ns"],cell["itl_ns"],
                                 native["ttft_ns"]//2,native["itl_ns"]//2))
            event("arrival",row=rid,external_ns=arrival-epoch,observed_ingress_ns=when-epoch,
                  ttft_due_ns=waiting[-1].due-epoch,itl_limit_ns=cell["itl_ns"])
            offers+=1
        now=perf_counter_ns()
        feasible=[]
        for offer in waiting:
            if not args.smoke and now+offer.prefill_cost>offer.due:
                event("rejected",row=offer.row["row"],time_ns=now-epoch,reason="native_prefill_predicted_late")
                rejected+=1
            else:
                feasible.append(offer)
        waiting=sorted(feasible,key=lambda x:(x.due,x.row["row"]))
        if waiting and None in slots:
            slot=slots.index(None)
            old=previous[slot]
            if old is not None:
                before=perf_counter_ns()
                old.archived=[(k.cpu(),v.cpu()) for k,v in history(old,store)]
                event("audit_spill",row=old.offer.row["row"],elapsed_ns=perf_counter_ns()-before,
                      bytes=sum(k.numel()*k.element_size()+v.numel()*v.element_size() for k,v in old.archived))
            offer=waiting.pop(0)
            event("admitted",row=offer.row["row"],slot=slot,start_ns=perf_counter_ns()-epoch)
            step=None
            if args.prefill_layers and decoding():
                visits=offer.row["ouro_depth"]
                segments=(store.layers+args.prefill_layers-1)//args.prefill_layers*visits
                estimate=offer.prefill_cost//segments
                last=perf_counter_ns()
                def step(layer):
                    nonlocal last,estimate
                    active=decoding()
                    if not active:
                        return
                    torch.musa.synchronize()
                    now=perf_counter_ns()
                    estimate=(3*estimate+(now-last))//4
                    last=now
                    def due(clients):
                        tick=sum(s.offer.native_itl//s.depth for s in clients)
                        return any(last+estimate+(s.depth-s.visit)*tick>=s.delivery[-1]+s.offer.itl for s in clients)
                    if not args.smoke and not due(active):
                        return
                    # Keep sampling on the in-progress official prefill's original random stream.
                    saved=torch.musa.get_rng_state().clone()
                    begin=last
                    count=0
                    try:
                        for _ in range(max(s.depth-s.visit for s in active)):
                            if not active or (count and (args.smoke or not due(active))):
                                break
                            tick=dispatch(active)
                            torch.musa.synchronize()
                            last=perf_counter_ns()
                            event("tick",**tick,host_return_ns=last-epoch,during_prefill=offer.row["row"])
                            count+=1
                            active=decoding()
                    finally:
                        torch.musa.set_rng_state(saved)
                    last=perf_counter_ns()
                    event("prefill_yield",row=offer.row["row"],layer=layer,start_ns=begin-epoch,
                          end_ns=last-epoch,visits=count,estimated_next_segment_ns=estimate)
            slots[slot]=install(model,store,offer,slot,args.prefill_layers,step)
            previous[slot]=None
        active=decoding()
        if active:
            tick=dispatch(active)
            event("tick",**tick,host_return_ns=perf_counter_ns()-epoch)
        for i,s in enumerate(slots):
            if s is None or (s.words[-1] not in eos and len(s.words)<s.offer.row["output_budget"]):
                continue
            gaps=[b-a for a,b in zip(s.delivery,s.delivery[1:])]
            ok=s.delivery[0]<=s.offer.due and max(gaps,default=0)<=s.offer.itl
            event("served",row=s.offer.row["row"],depth=s.depth,mode=s.offer.row["mode"],
                  words=s.words,deliveries_ns=[a-epoch for a in s.delivery],external_ns=s.offer.arrival-epoch,
                  ttft_due_ns=s.offer.due-epoch,itl_limit_ns=s.offer.itl,slo_pass=ok)
            passed+=int(ok)
            finished.append(s)
            previous[i]=s
            slots[i]=None
    stream.thread.join()
    if len(finished)+rejected!=len(rows):
        raise ValueError("service did not account for every arrival")
    event("window",arrivals=offers,admitted=len(finished),fully_on_time=passed,offered_span_ns=rows[-1]["arrival_100ns"]*100*args.scale,
          drain_from_first_ns=perf_counter_ns()-epoch,
          captures={w:dict(ms=b.cold_ms,count=b.attention_captures,evictions=b.evictions) for w,b in programs.items()})
    mismatches=[]
    for s in finished:
        certificate=verify(model,store,s)
        event("audit",**certificate)
        if not certificate["matched"]:
            mismatches.append(s.offer.row["row"])
    if mismatches:
        raise ValueError(f"CDB continuation differed from the actual native prefix for {mismatches}")


@torch.inference_mode()
def main(args):
    if args.attention_layout == "batched" and not args.smoke:
        raise ValueError("the padded batched attention layout differed from native KV on development request 2693")
    if bool(args.prices)!=(args.allocation!="cdb") or (args.prices and args.attention_layout!="native"):
        raise ValueError("elastic service requires the shared price menu and native singleton fallback")
    price_data=args.prices.read_bytes() if args.prices else None
    prices=SlotPrices(json.loads(price_data)) if price_data else None
    import torch_musa
    raw=args.manifest.read_bytes()
    ids=args.tokens.read_bytes()
    manifest=json.loads(raw)
    bounds=json.loads(args.bounds.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=bounds["manifest_sha256"] or hashlib.sha256(ids).hexdigest()!=manifest["token_cache_sha256"]:
        raise ValueError("changed native inputs or SLO table")
    table={(r["depth"],r["upper"],r["slo"]):r for p in bounds["panels"] if p["model"]=="ouro" for r in p["deadline_table"]}
    windows=[]
    tokens=json.loads(ids)
    for quarter in args.quarters:
        rows=[r for r in manifest["requests"] if r["quarter"]==quarter]
        if len(rows)!=48 or rows!=sorted(rows,key=lambda r:(r["arrival_100ns"],r["row"])):
            raise ValueError("incorrect arrival window")
        if any(token_sha(tokens[str(r["row"])]["ouro"])!=r["models"]["ouro"]["sha256"] for r in rows):
            raise ValueError("unexpected request tokens")
        if args.smoke:
            if quarter>=2:
                raise ValueError("semantic smoke requires a development window")
            wanted=((8,"greedy"),(4,"greedy"),(4,"sampling"))
            sample=[next(r for r in rows if (r["ouro_depth"],r["mode"])==pair
                         and r["models"]["ouro"]["tokens"]<=1536) for pair in wanted]
            rows=[dict(r,output_budget=min(4,r["output_budget"])) for r in rows if r in sample]
        windows.append(rows)
    model,_,source=load_ouro(args.model_dir,"musa")
    properties=torch.musa.get_device_properties(0)
    torch.musa.set_per_process_memory_fraction(42*2**30/properties.total_memory)
    capacity=manifest["common_position_limit"]
    if args.smoke:
        capacity=max(r["models"]["ouro"]["tokens"]+r["output_budget"] for rows in windows for r in rows)
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup",model="ouro",torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),
             device=torch.musa.get_device_name(0),slots=args.slots,scale=args.scale,smoke=args.smoke,quarters=args.quarters,
             attention_layout=args.attention_layout,eos=model.generation_config.eos_token_id,
             packed_attention_layout="causal_block" if prices is not None else None,
             prefill_layers=args.prefill_layers,force_development_interleave=bool(args.smoke and args.prefill_layers),
             allocation=args.allocation,slot_prices_sha256=hashlib.sha256(price_data).hexdigest() if price_data else None,
             manifest_sha256=hashlib.sha256(raw).hexdigest(),bounds_sha256=hashlib.sha256(args.bounds.read_bytes()).hexdigest(),
             policy=("EDF native prefill, at most one admission per outer decode tick, "
                     + ("mandatory roots and price-eligible speculative descendants"
                        if prices is not None else "mandatory visits at exact live width")))
        warm=next(r for r in manifest["requests"] if r["split"]=="development")
        emit(kind="warmup",**generate(model,"ouro",warm,tokens[str(warm["row"])]["ouro"][:64],2))
        bank=OuroStore(model,[capacity]*args.slots,8)
        programs={}
        for rows in windows:
            replay(model,source,bank,programs,rows,tokens,table,args,emit,prices)
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model_dir","manifest","tokens","bounds","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--quarters",type=int,nargs="+",required=True)
    p.add_argument("--scale",type=int,choices=(1,20),default=1)
    p.add_argument("--slots",type=int,choices=(1,2,3),default=3)
    p.add_argument("--attention-layout",choices=("native","batched"),default="native")
    p.add_argument("--prefill-layers",type=int,choices=(0,4),default=0)
    p.add_argument("--allocation",choices=("cdb","uniform","generic","margin"),default="cdb")
    p.add_argument("--prices",type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
