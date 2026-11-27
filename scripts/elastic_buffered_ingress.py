"""Let a verified-word buffer cover one ordinary native request at a real arrival."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter_ns, sleep

import torch

from elastic_admission import cost
from elastic_cdb_open import options
from elastic_frontier_service import REVISION, file_sha
from elastic_ingress_credit import CAPACITY, available_ns, choose, pace
from elastic_native_open import TimedArrivals
from elastic_ouro_reference import fresh_cache, tensor_sha
from elastic_slo_native import generate, load_native
from elastic_trace_prompts import token_sha


class Receiver:
    """Publish ready tokens to a CPU client while another generation owns the GPU."""
    def __init__(self, itl):
        self.spacing = pace(itl)
        self.pending = deque()
        self.words, self.times = [], []
        self.condition = Condition()
        self.closed = False
        self.thread = Thread(target=self.serve,daemon=True)
        self.thread.start()

    def release(self):
        self.words.append(self.pending.popleft())
        self.times.append(perf_counter_ns())

    def push(self, word):
        with self.condition:
            self.pending.append(word)
            now = perf_counter_ns()
            if not self.times or len(self.pending)>CAPACITY or now>=self.times[-1]+self.spacing:
                self.release()
            self.condition.notify()

    def credit(self, resume):
        with self.condition:
            now = perf_counter_ns()
            last, q = self.times[-1], len(self.pending)
            return now, last, q, available_ns(last,q,self.spacing,now,resume)

    def serve(self):
        with self.condition:
            while not self.closed:
                if not self.pending:
                    self.condition.wait()
                    continue
                delay = self.times[-1]+self.spacing-perf_counter_ns()
                if delay>0:
                    self.condition.wait(delay/1e9)
                else:
                    self.release()
            while self.pending:
                self.release()

    def finish(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join()


class Sink:
    def __init__(self, ids, after):
        self.ids, self.after = ids, after
        self.started = False
        self.words, self.ready = [], []
        self.first_rng = None

    def put(self, value):
        if not self.started:
            if value.reshape(-1).tolist() != self.ids:
                raise ValueError("wrong request supplied to the native streamer")
            self.started = True
            return
        word = int(value)
        self.ready.append(perf_counter_ns())
        self.words.append(word)
        if len(self.words)==1:
            self.first_rng = torch.musa.get_rng_state().clone()
        if self.after:
            self.after(self)

    def end(self):
        pass


def run_native(model, row, ids, after=None, limit=None):
    depth = row["ouro_depth"]
    old = model.config.total_ut_steps,model.model.total_ut_steps
    cpu_rng, device_rng = torch.get_rng_state(),torch.musa.get_rng_state().clone()
    try:
        model.config.total_ut_steps = model.model.total_ut_steps = depth
        cache = fresh_cache(depth,len(model.model.layers))
        torch.manual_seed(row["seed"])
        torch.musa.manual_seed(row["seed"])
        sink = Sink(ids,after)
        count = min(row["output_budget"],limit) if limit else row["output_budget"]
        out = model.generate(input_ids=torch.tensor([ids],device="musa"),generation_config=options(model,row,count),
                             past_key_values=cache,exit_at_step=depth-1,logits_to_keep=1,streamer=sink,
                             return_dict_in_generate=True,output_logits=True)
        if out.sequences[0,len(ids):].tolist()!=sink.words or len(sink.words)!=len(out.logits):
            raise ValueError("native generate output and streamed words differ")
        stops=model.generation_config.eos_token_id
        if len(sink.words)!=count and sink.words[-1] not in (stops if isinstance(stops,list) else [stops]):
            raise ValueError("incomplete native request")
        return dict(sink=sink,cache=cache,logits=out.logits,row=row["row"],limit=count)
    finally:
        model.config.total_ut_steps,model.model.total_ut_steps = old
        torch.set_rng_state(cpu_rng)
        torch.musa.set_rng_state(device_rng)


def kv_digest(cache, start, end):
    digester = hashlib.sha256()
    for layer in cache.layers:
        for tensor in (layer.keys,layer.values):
            if tensor.size(2)!=end:
                raise ValueError("cache length disagrees with native stop")
            part=tensor[:,:,start:].detach().contiguous().view(torch.uint8).cpu().numpy()
            digester.update(part.tobytes())
    return digester.hexdigest()


def snapshot(native):
    source=native["sink"]
    n=len(source.ids)
    cache=native["cache"]
    prefix=[(layer.keys[:,:,:n].contiguous().cpu(),layer.values[:,:,:n].contiguous().cpu()) for layer in cache.layers]
    return dict(row=native["row"],limit=native["limit"],words=source.words,prefix=prefix,
                first_rng=source.first_rng.cpu(),prompt_sha=token_sha(source.ids),
                first_logits_sha=tensor_sha(native["logits"][0].float()),
                suffix_logits_sha=[tensor_sha(x.float()) for x in native["logits"][1:]],
                suffix_kv_sha=kv_digest(cache,n,n+len(source.words)-1))


def audit(model, row, ids, state):
    if token_sha(ids)!=state["prompt_sha"] or row["row"]!=state["row"]:
        raise ValueError("snapshot/request mismatch")
    depth=row["ouro_depth"]
    model.config.total_ut_steps = model.model.total_ut_steps = depth
    count=len(state["words"])-1
    cache=fresh_cache(depth,len(model.model.layers))
    if len(state["prefix"])!=len(model.model.layers)*depth:
        raise ValueError("incomplete prompt cache")
    for i,(k,v) in enumerate(state["prefix"]):
        cache.update(k.to("musa"),v.to("musa"),i)
    words=state["words"][:1]
    digests=[]
    if count:
        torch.manual_seed(row["seed"])
        torch.musa.set_rng_state(state["first_rng"])
        out=model.generate(input_ids=torch.tensor([ids+words],device="musa"),generation_config=options(model,row,count),
                           past_key_values=cache,exit_at_step=depth-1,logits_to_keep=1,
                           return_dict_in_generate=True,output_logits=True)
        words=out.sequences[0,len(ids):].tolist()
        digests=[tensor_sha(x.float()) for x in out.logits]
    kv=kv_digest(cache,len(ids),len(ids)+len(words)-1)
    return dict(row=row["row"],words=len(words),first_logits_sha=state["first_logits_sha"],
                word_match=words==state["words"],all_suffix_logits_match=digests==state["suffix_logits_sha"],
                kv_sha=kv,all_suffix_kv_match=kv==state["suffix_kv_sha"])


def verify(model, rows, tokens, states, emit):
    for state in states:
        rid=state["row"]
        result=audit(model,rows[rid],tokens[str(rid)]["ouro"],state)
        emit(kind="audit",**result)
        if not all(result[k] for k in ("word_match","all_suffix_logits_match","all_suffix_kv_match")):
            raise ValueError("native continuation after actual prefill differed")


def open_arrivals(model, rows, tokens, table, anchor, after_last, busy_ns, emit):
    selected=[r for r in rows.values() if anchor<=r["row"]<after_last]
    if [r["row"] for r in selected]!=list(range(anchor,after_last)):
        raise ValueError("missing arrival inside cohort")
    anchor_row=rows[anchor]
    predictor={r["row"]:cost(r,"ouro",table) for r in selected}
    orig=anchor_row["arrival_100ns"]
    stream=TimedArrivals([dict(r,arrival_100ns=r["arrival_100ns"]-orig) for r in selected],20)
    epoch=stream.epoch
    waiting,offers,guests={}, {}, []
    def receive(block=False):
        for row,ingress in stream.receive(block):
            rid=row["row"]
            a=stream.ready[rid]
            pre,whole,cell=predictor[rid]
            o=dict(row=rid,arrival=a,due=a+cell["ttft_ns"],prefill=pre,whole=whole)
            offers[rid]=o
            if rid!=anchor:
                waiting[rid]=o
            emit(kind="arrival",row=rid,external_ns=a-epoch,observed_ns=ingress-epoch,
                 due_ns=o["due"]-epoch,itl_ns=cell["itl_ns"],prefill_estimate_ns=pre,work_estimate_ns=whole)
    receive(True)
    if anchor not in offers:
        raise ValueError("incumbent did not arrive first")
    # The preceding native request was still using the card at this external arrival.
    remaining=epoch+busy_ns-perf_counter_ns()
    if remaining>0:
        sleep(remaining/1e9)
    emit(kind="incumbent_start",prior_busy_ns=busy_ns,actual_ns=perf_counter_ns()-epoch)
    _,_,cell=predictor[anchor]
    receiver=Receiver(cell["itl_ns"])
    ru=table[anchor_row["ouro_depth"],cell["upper"],"relaxed"]["itl_ns"]//2
    decisions=[]
    def on_word(sink):
        receiver.push(sink.words[-1])
        receive()
        if guests or not waiting or len(sink.words)>=anchor_row["output_budget"]:
            return
        now,last,queued,credit=receiver.credit(ru)
        pool=[o for o in waiting.values() if now<=o["due"]]
        chosen=choose(pool,now,credit)
        if pool:
            decisions.append(dict(word=len(sink.words),now_ns=now-epoch,last_ns=last-epoch,queued=queued,
                                  credit_ns=credit,offered=[o["row"] for o in pool],chosen=chosen["row"] if chosen else None))
        if chosen:
            rid=chosen["row"]
            guest_start=perf_counter_ns()
            guest=run_native(model,rows[rid],tokens[str(rid)]["ouro"])
            guests.append(guest)
            emit(kind="interrupt",row=rid,word=len(sink.words),start_ns=guest_start-epoch,end_ns=perf_counter_ns()-epoch,
                 queued=queued,credit_ns=credit)
            del waiting[rid]
    try:
        incumbent=run_native(model,anchor_row,tokens[str(anchor)]["ouro"],on_word)
    finally:
        receiver.finish()
    drain=perf_counter_ns()-epoch
    if receiver.words!=incumbent["sink"].words:
        raise ValueError("client buffer changed words or order")
    while len(offers)<len(selected):
        receive(True)
    stream.thread.join()
    results=[incumbent,*guests]
    for native in results:
        rid=native["row"]
        ready=native["sink"].ready
        delivered=receiver.times if rid==anchor else ready
        limit=predictor[rid][2]["itl_ns"]
        on_time=(delivered[0]<=offers[rid]["due"] and all(y-x<=limit for x,y in zip(delivered,delivered[1:])))
        emit(kind="served",row=rid,words=native["sink"].words,ready_ns=[t-epoch for t in ready],
             delivered_ns=[t-epoch for t in delivered],slo_pass=on_time)
    emit(kind="window",origin_100ns=orig,arrivals=len(offers),rejected=sorted(waiting),drain_ns=drain,
         decisions=decisions,cap=CAPACITY,pace_ns=receiver.spacing,resume_ns=ru)
    return results


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    manifest_sha=file_sha(args.manifest)
    trace=json.loads(args.manifest.read_bytes())
    if file_sha(args.tokens)!=trace["token_cache_sha256"]:
        raise ValueError("token cache changed")
    rows={r["row"]:r for r in trace["requests"]}
    tokens=json.loads(args.tokens.read_bytes())
    for r in rows.values():
        if token_sha(tokens[str(r["row"])]["ouro"])!=r["models"]["ouro"]["sha256"]:
            raise ValueError("altered native prompt")
    bound=json.loads(args.bounds.read_bytes())
    if bound["manifest_sha256"]!=manifest_sha:
        raise ValueError("deadline source changed")
    schema=next(p["deadline_table"] for p in bound["panels"] if p["model"]=="ouro")
    table={(r["depth"],r["upper"],r["slo"]):r for r in schema}
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",mode=args.mode,manifest_sha256=manifest_sha,tokens_sha256=trace["token_cache_sha256"],
             model_revision=REVISION,bounds_sha256=file_sha(args.bounds),gpu=torch.musa.get_device_name(0),
             torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),transformers=transformers.__version__)
        props=torch.musa.get_device_properties(0)
        torch.musa.set_per_process_memory_fraction(42*2**30/props.total_memory)
        model=load_native("ouro",args.model)
        if args.mode=="dev":
            def example(mode,depth):
                return next(r for r in rows.values() if r["split"]=="development" and r["mode"]==mode
                            and r["ouro_depth"]==depth and r["models"]["ouro"]["tokens"]<=512)
            a,b=example("sampling",8),example("greedy",4)
            for parent,child in ((a,b),(b,a)):
                nested=[]
                def interrupt(sink):
                    if len(sink.words)==2:
                        rid=child["row"]
                        nested.append(run_native(model,child,tokens[str(rid)]["ouro"],limit=4))
                rid=parent["row"]
                outer=run_native(model,parent,tokens[str(rid)]["ouro"],interrupt,limit=5)
                if len(nested)!=1:
                    raise ValueError("development interruption never ran")
                verify(model,rows,tokens,[snapshot(r) for r in [outer,*nested]],emit)
        elif args.mode=="open":
            if args.snapshot is None or args.snapshot.exists():
                raise ValueError("need an unused output snapshot")
            source=Path("evidence/207/ouro-edf-stretch2.jsonl")
            base=[json.loads(line) for line in source.read_bytes().splitlines()]
            if (base[0]["manifest_sha256"]!=manifest_sha or base[0]["time_scale"]!=20
                    or base[-1]["kind"]!="complete"):
                raise ValueError("ordinary clock does not match this arrival window")
            original=next(r for r in base if r["kind"]=="served" and r["row"]==14119)
            busy=original["start_ns"]-original["external_ns"]
            warm=next(r for r in rows.values() if r["split"]=="development")
            generate(model,"ouro",warm,tokens[str(warm["row"])]["ouro"][:64],2)
            emit(kind="warmup",row=warm["row"],ordinary_clock_sha256=file_sha(source))
            results=open_arrivals(model,rows,tokens,table,14119,14131,busy,emit)
            states=[snapshot(r) for r in results]
            args.snapshot.parent.mkdir(parents=True,exist_ok=True)
            tmp=args.snapshot.with_suffix(".partial")
            torch.save(dict(manifest=manifest_sha,revision=REVISION,states=states),tmp)
            tmp.replace(args.snapshot)
            emit(kind="snapshot",bytes=args.snapshot.stat().st_size,sha256=file_sha(args.snapshot),
                 outputs=[{k:s[k] for k in ("row","words","first_logits_sha","suffix_logits_sha","suffix_kv_sha")}
                          for s in states])
        else:
            if args.snapshot is None or file_sha(args.snapshot)!=args.snapshot_sha:
                raise ValueError("wrong paid snapshot")
            s=torch.load(args.snapshot,map_location="cpu",mmap=True,weights_only=True)
            if s["manifest"]!=manifest_sha or s["revision"]!=REVISION:
                raise ValueError("changed native inputs")
            emit(kind="restored",sha256=args.snapshot_sha)
            verify(model,rows,tokens,s["states"],emit)
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("model","manifest","tokens","bounds","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("--mode",choices=("dev","open","audit"),required=True)
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--snapshot-sha")
    main(p.parse_args())
