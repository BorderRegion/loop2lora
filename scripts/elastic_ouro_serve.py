"""Run actual CDB and shallow-draft wavefront schedules from the same independently owned Ouro prefixes."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_ouro_bucket import OuroBucket, OuroStore
from elastic_ouro_reference import config, fresh_cache, sample_logits, tensor_sha
from elastic_ouro_repeat import copy_prefix
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


def select_cohort(rows, depth, size, match_length):
    eligible = [r for r in rows if r["split"]=="development" and r["ouro_depth"]==depth]
    return sorted(eligible, key=lambda r:(abs(r["models"]["ouro"]["tokens"]-match_length),r["row"]))[:size]


@dataclass
class Node:
    pos: int
    depth: int
    hidden: torch.Tensor
    rng: object
    guess: int | None = None
    after_guess: object = None


class Lane:
    def __init__(self, slot, info, window):
        self.slot, self.info = slot,info
        self.words = [info["first"]]
        self.receipts = [0.0]
        self.rng = info["rng"]
        self.ring = [None]*(window+2)
        self.head = self.tail = self.work = 0
        self.epoch = self.waste = self.rejected = self.accepted = 0

    def active(self):
        return [self.ring[j%len(self.ring)] for j in range(self.head,self.tail)]

    def maybe_add(self, model, window, eos):
        count = self.tail-self.head
        if (len(self.words)+count>=self.info["limit"] or self.words[-1] in eos or count>=window+1):
            return
        previous = self.ring[(self.tail-1)%len(self.ring)] if count else None
        word = previous.guess if previous is not None else self.words[-1]
        if word is None or word in eos:
            return
        position = self.info["length"]+len(self.words)-1+count
        x = model.model.embed_tokens(torch.tensor([[word]],dtype=torch.long,device="musa"))
        self.ring[self.tail%len(self.ring)] = Node(position,0,x,previous.after_guess if previous else self.rng)
        self.tail += 1

    def commit(self, node, word, rng, clock):
        if self.ring[self.head%len(self.ring)] is not node:
            raise ValueError("out-of-order target commit")
        self.words.append(word)
        self.receipts.append(clock)
        self.rng = rng
        self.work -= node.depth
        self.head += 1
        if node.guess is not None:
            self.accepted += int(node.guess==word)
            self.rejected += int(node.guess!=word)
        if node.guess is not None and word!=node.guess:
            self.waste += self.work
            self.work = 0
            self.tail = self.head
            self.epoch += 1


def draw(logits, mode, state):
    word = sample_logits(logits,mode,state)
    return word, torch.musa.get_rng_state().clone() if mode=="sampling" else None


def prepare(model, row, ids, mode, budget, *, retain_kv_reference=False):
    depth = model.config.total_ut_steps
    layers = len(model.model.layers)
    x = torch.tensor([ids],device="musa")
    prefix = fresh_cache(depth,layers)
    torch.manual_seed(row["seed"])
    torch.musa.manual_seed(row["seed"])
    torch.musa.synchronize()
    before = perf_counter_ns()
    seq = model.generate(input_ids=x, past_key_values=prefix, generation_config=config(model,mode,1),
                         exit_at_step=depth-1, logits_to_keep=1)
    first = int(seq[0,-1])
    ttft = (perf_counter_ns()-before)/1e6
    rng = torch.musa.get_rng_state().clone() if mode=="sampling" else None
    limit = min(budget,row["output_budget"])
    ref = copy_prefix(prefix,depth,layers)
    eos = model.config.eos_token_id
    eos = {eos} if isinstance(eos,int) else set(eos or [])
    logits = []
    if limit>1 and first not in eos:
        if rng is not None:
            torch.musa.set_rng_state(rng)
        result = model.generate(input_ids=seq, past_key_values=ref, generation_config=config(model,mode,limit-1),
                                exit_at_step=depth-1,logits_to_keep=1,return_dict_in_generate=True,output_logits=True)
        words = result.sequences[0,len(ids):].tolist()
        logits = [tensor_sha(t.float()) for t in result.logits]
    else:
        words = [first]
    gold_kv = []
    kv_reference = None
    if len(words)>1:
        suffix = [getattr(s,k)[0,:,len(ids):].transpose(0,1).contiguous()
                  for s in ref.layers for k in ("keys","values")]
        assert all(x.size(0)==len(words)-1 for x in suffix)
        by_position = torch.stack(suffix,dim=1)
        gold_kv = [tensor_sha(v) for v in by_position]
        if retain_kv_reference:
            kv_reference = by_position.cpu()
    info = dict(row=row["row"],length=len(ids),limit=limit,first=first,rng=rng,mode=mode,
                prefix=prefix,words=words,logits=logits,kv=gold_kv,prefill_ttft_ms=ttft)
    if retain_kv_reference:
        info["kv_reference"] = kv_reference
    return info


def serve(model, source, store, programs, cohort, proposal_depth, window, audit, emit, observe_margins=False,
          attention_layout="native", natural_width=False):
    depth = model.config.total_ut_steps
    eos = model.config.eos_token_id
    eos = {eos} if isinstance(eos,int) else set(eos or [])
    lanes = [Lane(i,info,window) for i,info in enumerate(cohort)]
    # All arms reuse the immutable, already installed input prefix. No reference
    # values for the following decode are supplied to the engine.
    torch.musa.synchronize()
    start = perf_counter_ns()
    initial_capture_ms = sum(p.cold_ms for p in programs.values())
    ticks, rows, head_reads = [], 0, 0
    failures = []
    observations = {}
    if observe_margins and not audit:
        raise ValueError("diagnostic readout requires a separate audit arm")
    while any(len(l.words)<l.info["limit"] and l.words[-1] not in eos for l in lanes):
        jobs, nodes = [], []
        for lane in lanes:
            lane.maybe_add(model,window,eos)
            ready = lane.active()
            for i,node in enumerate(ready):
                if i and ready[i-1].depth<=node.depth:
                    raise ValueError("consumer would read an unfinished ancestor visit")
                jobs.append((lane.slot,node.depth,node.pos,node.hidden))
                nodes.append((lane,node))
        if not jobs:
            raise ValueError("live requests with no executable target")
        buckets = (1,2,4,8,16,32,48,64)
        widths=[]
        for left in range(0,len(jobs),buckets[-1]):
            chunk=jobs[left:left+buckets[-1]]
            width=len(chunk) if natural_width else next(w for w in buckets if w>=len(chunk))
            widths.append(width)
            if width not in programs:
                programs[width]=OuroBucket(model,source,store,width,attention_layout=attention_layout)
            updated=programs[width].run(chunk)
            for (lane,node),state in zip(nodes[left:left+len(chunk)],updated,strict=True):
                node.hidden=state
                node.depth+=1
                lane.work+=1
        decisions=[]
        for lane,node in nodes:
            if not lane.head <= node.pos-lane.info["length"] < lane.tail:
                continue
            terminal=node.depth==depth
            if not terminal and (not window or node.depth!=proposal_depth):
                continue
            scores=model.lm_head(node.hidden)[:,-1]
            head_reads+=1
            if not terminal:
                node.guess,node.after_guess=draw(scores,lane.info["mode"],node.rng)
                if observe_margins:
                    top = scores.float().topk(2).values[0].tolist()
                    observations[lane.slot,lane.epoch,node.pos] = dict(
                        slot=lane.slot, epoch=lane.epoch, position=node.pos, guess=node.guess,
                        margin=top[0]-top[1], unverified_ancestors=node.pos-lane.info["length"]-lane.head,
                        outcome="discarded")
                continue
            word,after=draw(scores,lane.info["mode"],lane.rng)
            clock=(perf_counter_ns()-start)/1e6
            out_index=len(lane.words)
            if observe_margins and node.guess is not None:
                observations[lane.slot,lane.epoch,node.pos]["outcome"] = (
                    "accepted" if word==node.guess else "rejected")
            lane.commit(node,word,after,clock)
            decisions.append((lane.slot,node.pos,word,node.guess))
            if audit:
                origin=lane.info
                valid=(out_index<len(origin["words"]) and word==origin["words"][out_index]
                       and tensor_sha(scores.float())==origin["logits"][out_index-1]
                       and tensor_sha(store.position(lane.slot,node.pos))==origin["kv"][out_index-1])
                if not valid:
                    failures.append(dict(slot=lane.slot,position=node.pos,output_index=out_index,
                                         word=word,expected=origin["words"][out_index] if out_index<len(origin["words"]) else None,
                                         logits_sha=tensor_sha(scores.float()),kv_sha=tensor_sha(store.position(lane.slot,node.pos)),
                                         expected_logits_sha=origin["logits"][out_index-1] if out_index<=len(origin["logits"]) else None,
                                         expected_kv_sha=origin["kv"][out_index-1] if out_index<=len(origin["kv"]) else None))
                    break
        rows+=len(jobs)
        ticks.append(dict(rows=[[s,d,p] for s,d,p,_ in jobs],physical_widths=widths,commits=decisions))
        if failures:
            break
    torch.musa.synchronize()
    elapsed=(perf_counter_ns()-start)/1e6
    summary=[]
    for lane in lanes:
        clocks=lane.receipts
        summary.append(dict(row=lane.info["row"],words=lane.words,expected_count=len(lane.info["words"]),
                            words_match=lane.words==lane.info["words"],committed_ms=clocks,
                            itl_ms=[b-a for a,b in zip(clocks,clocks[1:])], rejected=lane.rejected,
                            accepted=lane.accepted,rollback_epochs=lane.epoch,discarded_core_rows=lane.waste))
    diagnostics = {"issued_proposals":list(observations.values())} if observe_margins else {}
    emit(kind="arm",proposal_depth=proposal_depth,window=window,audit=audit,**diagnostics,
         elapsed_ms=elapsed,core_rows=rows,head_reads=head_reads,ticks=ticks,lanes=summary,failures=failures,
         capture_ms_in_arm=sum(p.cold_ms for p in programs.values())-initial_capture_ms,
         captures={w:dict(total_ms=p.cold_ms,attention=p.attention_captures,evictions=p.evictions)
                   for w,p in programs.items()})
    return not failures and all(x["words_match"] for x in summary)


@torch.inference_mode()
def main(args):
    import torch_musa
    model,_,source=load_ouro(args.model_dir,"musa")
    model.config.total_ut_steps=model.model.total_ut_steps=args.depth
    if hasattr(torch.musa,"set_per_process_memory_fraction"):
        torch.musa.set_per_process_memory_fraction(42*2**30/torch.musa.get_device_properties(0).total_memory)
    manifest=json.loads(args.manifest.read_text())
    raw=args.tokens.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest["token_cache_sha256"]
    tokens=json.loads(raw)
    selected=select_cohort(manifest["requests"],args.depth,args.concurrency,args.length)
    assert len(selected)==args.concurrency and 0<args.proposal_depth<args.depth and args.limit>=2
    with args.output.open("x",buffering=1) as f:
        def emit(**v):
            f.write(json.dumps(v,allow_nan=False)+"\n")
        emit(kind="setup",depth=args.depth,concurrency=args.concurrency,rows=[r["row"] for r in selected],
             limit=args.limit,mode=args.mode,attention_layout=args.attention_layout,natural_width=args.natural_width,
             scope="closed decode from actual shared prefill; includes cold graphs where built",
             manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
        cohort=[]
        capacities=[r["models"]["ouro"]["tokens"]+min(args.limit,r["output_budget"]) for r in selected]
        store=OuroStore(model,capacities,args.depth)
        for slot,row in enumerate(selected):
            ids=tokens[str(row["row"])]["ouro"]
            assert token_sha(ids)==row["models"]["ouro"]["sha256"]
            item=prepare(model,row,ids,row["mode"] if args.mode=="mixed" else args.mode,args.limit)
            store.seed(slot,item.pop("prefix"),len(ids))
            cohort.append(item)
        emit(kind="prefixes",lengths=[c["length"] for c in cohort],ttft_native_ms=[c["prefill_ttft_ms"] for c in cohort],
             kv_pool_bytes=2*store.keys.numel()*store.keys.element_size())
        programs={}
        order = [(True,0),(True,args.window)]
        for repeat in range(args.repeats):
            order.extend((False,w) for w in ((0,args.window) if repeat%2==0 else (args.window,0)))
        for check,window in order:
            if not serve(model,source,store,programs,cohort,args.proposal_depth,window,check,emit,
                         attention_layout=args.attention_layout,natural_width=args.natural_width):
                raise ValueError("served prefix diverged from official same-state continuation")
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("model_dir","manifest","tokens","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--attention-layout",choices=("native","batched"),default="native")
    p.add_argument("--natural-width",action="store_true")
    p.add_argument("--concurrency",type=int,default=2)
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--limit",type=int,default=5)
    p.add_argument("--window",type=int,default=2)
    p.add_argument("--proposal-depth",type=int,default=1)
    p.add_argument("--mode",choices=("mixed","greedy","sampling"),default="greedy")
    p.add_argument("--repeats",type=int,default=1)
    main(p.parse_args())
