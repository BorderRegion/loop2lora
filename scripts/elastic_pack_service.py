"""Advance Ouro requests with causal row packing, per-visit screening and contiguous speculative suffixes."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from elastic_copy_frontier import block_draft
from elastic_copy_verify import compare, poison_tail
from elastic_ouro_bucket import OuroBucket, OuroStore
from elastic_ouro_reference import select_requests
from elastic_ouro_serve import draw, prepare
from elastic_slot_allocation import SlotAllocator
from elastic_slot_prices import SlotPrices
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


@dataclass
class Cell:
    token: int
    rng: object = None
    hidden: object = None
    prediction: int | None = None
    after: object = None
    margin: float | None = None


class PackedRequest:
    def __init__(self, slot, ids, info, depth, stops):
        self.slot, self.ids, self.info = slot, ids, info
        self.stops = stops
        self.words = [info["first"]]
        self.rng = info["rng"]
        self.cells = [None] * (info["limit"] - 1)
        self.head = self.tail = 0
        # The first uncomputed input on each visit. A rejected suffix is invalid
        # immediately at tail; these R counters account for its already paid work.
        self.front = [0] * depth
        self.scores = []
        self.deliveries = []

    def done(self):
        return self.words[-1] in self.stops or self.head == len(self.cells)

    def extend(self, width):
        if self.done() or self.tail == len(self.cells) or not width:
            return 0
        if self.head == self.tail:
            token, rng = self.words[-1], self.rng
        else:
            last = self.cells[self.tail - 1]
            token, rng = last.prediction, last.after
        if token is None or token in self.stops:
            return 0
        extra = []
        if width > 1:
            known = self.ids + self.words[:-1] + [self.cells[i].token for i in range(self.head,self.tail)] + [token]
            extra = block_draft(known, len(self.cells)-self.tail, width-1, self.stops)
        self.cells[self.tail] = Cell(token, rng)
        self.tail += 1
        for token in extra:
            self.cells[self.tail] = Cell(token)
            self.tail += 1
        return 1 + len(extra)

    def backlog(self, visit):
        end = self.front[visit-1] if visit else self.tail
        return end - self.front[visit]

    def screen(self, index, visit, word, after):
        cell = self.cells[index]
        cell.prediction, cell.after = word, after
        dropped = [0] * len(self.front)
        rejected = False
        successor = index+1
        if successor < self.tail:
            if self.cells[successor].token != word:
                self.tail = successor
                rejected = True
                for d,end in enumerate(self.front):
                    dropped[d] = max(0,end-successor)
                    self.front[d] -= dropped[d]
            else:
                self.cells[successor].rng = after
        if visit == len(self.front)-1:
            if index != self.head or cell.token != self.words[-1]:
                raise ValueError("out-of-order final verification")
            self.words.append(word)
            self.rng = after
            self.head += 1
            self.cells[index] = None
        return rejected, dropped


def execute_tick(model, source, store, programs, tasks, policy, layout, slots, fixed, epoch,
                 *, bucket_factory=OuroBucket, max_physical_width=16, optional_reads=None):
    if not tasks:
        raise ValueError("live hypothesis has no executable cell")
    for lane, visit, index, cell in tasks:
        if visit == 0:
            cell.hidden = model.model.embed_tokens(torch.tensor([[cell.token]],device="musa"))
        if cell.hidden is None:
            raise ValueError("uninitialized hidden state in a deep backlog")
    widths = []
    for begin in range(0, len(tasks), max_physical_width):
        chunk = tasks[begin:begin+max_physical_width]
        width = len(chunk)
        widths.append(width)
        if width not in programs:
            programs[width] = bucket_factory(model,source,store,width)
        jobs = [(lane.slot,visit,len(lane.ids)+i,cell.hidden) for lane,visit,i,cell in chunk]
        hidden = programs[width].run(jobs,attention_layout=layout)
        for (lane,visit,i,cell),state in zip(chunk,hidden,strict=True):
            if lane.front[visit] != i:
                raise ValueError("gap inside a causal row")
            cell.hidden = state
            lane.front[visit] = i+1
    # The oldest still-live input screens first, so an already invalidated
    # suffix needs neither a vocabulary read nor any target RNG advance.
    decisions, margins = [], []
    dropped = [0]*store.depth
    for lane,visit,i,cell in sorted(tasks,key=lambda t:(t[0].slot,t[2])):
        terminal = visit == len(lane.front)-1
        if i >= lane.tail:
            continue
        if not terminal and optional_reads is not None and (lane.slot,visit,i) not in optional_reads:
            continue
        if not terminal and policy in ("static","binary2","cdb") and not (fixed and visit==0):
            continue
        if not terminal and slots is not None and not slots["price_allows_expansion"] and lane.tail==lane.head+1:
            continue
        scores = model.lm_head(cell.hidden)[:, -1]
        if slots is not None and policy!="uniform" and visit==0:
            top = scores.float().topk(2).values[0].tolist()
            cell.margin = top[0]-top[1]
            margins.append([lane.slot,i,cell.margin])
        rng = lane.rng if terminal else cell.rng
        if lane.info["mode"] == "sampling" and rng is None:
            raise ValueError("missing per-request sampling state")
        word,after = draw(scores,lane.info["mode"],rng)
        if terminal:
            lane.deliveries.append(perf_counter_ns()-epoch)
            lane.scores.append(scores)
        rejection, lost = lane.screen(i,visit,word,after)
        for d,n in enumerate(lost):
            dropped[d] += n
        decisions.append([lane.slot,visit,i,word,rejection])
    return dict(rows=[[l.slot,v,i] for l,v,i,_ in tasks],physical_widths=widths,
                readouts=decisions,discarded_visits=dropped,shallow_margins=margins)


def run_arm(model, source, store, programs, cohort, stops, policy, layout, emit, *, prices=None,
            pack_plan=None, bucket_factory=OuroBucket, max_physical_width=16):
    lanes = [PackedRequest(slot, ids, info, store.depth, stops) for slot,(ids,info) in enumerate(cohort)]
    for lane in lanes:
        poison_tail(store,lane.slot,len(lane.ids))
    captures_before = sum(b.cold_ms for b in programs.values())
    torch.musa.synchronize()
    start = perf_counter_ns()
    ticks, readouts = [], 0
    allocator = SlotAllocator(prices,policy) if policy in ("uniform","margin","generic") else None
    if allocator is not None and prices is None:
        raise ValueError("missing physical price menu")
    while active := [lane for lane in lanes if not lane.done()]:
        slots = None
        if pack_plan is not None:
            pass_start = perf_counter_ns()
        fixed = policy=="static" or (policy=="binary2" and len(active)<=2)
        if pack_plan is not None:
            tasks, issued, view = pack_plan.choose(active)
            first_deep, admit = sum(view["backlog"]), view["admit"]
        elif allocator is not None:
            tasks,slots = allocator.choose(active,perf_counter_ns()-start,Cell)
            issued = slots["starts"]
            first_deep = sum(lane.backlog(1) for lane in active)
            admit = True
        else:
            if fixed:
                issued = [lane.extend(int(lane.tail-lane.head<3)) for lane in active]
            elif policy in ("cdb","binary2"):
                issued = [lane.extend(int(lane.head == lane.tail)) for lane in active]
            elif policy in ("pipeline","blocks2"):
                issued = [lane.extend(8) for lane in active]
            else:
                raise ValueError("unknown serving policy")
            first_deep = sum(lane.backlog(1) for lane in active)
            admit = policy != "blocks2" or first_deep >= 2*len(active) or not any(issued)
            tasks = []
            for lane in active:
                for visit in range(store.depth):
                    if visit == 1 and not admit:
                        continue
                    end = lane.front[visit] + min(8, lane.backlog(visit))
                    tasks.extend((lane, visit, i, lane.cells[i]) for i in range(lane.front[visit],end))
        tick = execute_tick(model,source,store,programs,tasks,policy,layout,slots,fixed,start,
                            bucket_factory=bucket_factory,max_physical_width=max_physical_width)
        if pack_plan is not None:
            # Screening each advanced live row materializes its sampled/greedy word on the host.
            duration = perf_counter_ns()-pass_start
            tick["pass_ns"], tick["eoq"] = duration, view
            pack_plan.observe(tick,len(active),duration)
        readouts += len(tick["readouts"])
        tick.update(starts=issued,first_deep_backlog=first_deep,first_deep_admitted=admit)
        if slots is not None:
            tick["allocation"]=slots
        ticks.append(tick)
    torch.musa.synchronize()
    elapsed = perf_counter_ns()-start
    emit(kind="service",policy=policy,layout=layout,elapsed_ns=elapsed,ticks=ticks,readouts=readouts,
         capture_ms=sum(b.cold_ms for b in programs.values())-captures_before,
         clients=[dict(row=l.info["row"],words=l.words,deliveries_ns=l.deliveries) for l in lanes])
    matched = True
    for lane in lanes:
        info = lane.info
        checks = [compare(info,i,word,score,store.position(lane.slot,len(lane.ids)+i-1),store.layers)
                  for i,(word,score) in enumerate(zip(lane.words[1:],lane.scores,strict=True),1)]
        ok = lane.words == info["words"] and all("error" not in r for r in checks)
        emit(kind="audit",policy=policy,row=info["row"],matched=ok,checks=checks)
        matched &= ok
    return matched


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    payload = args.tokens.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["token_cache_sha256"]:
        raise ValueError("unexpected token cache")
    ids = json.loads(payload)
    prices=None
    config={}
    if args.prices:
        if not args.bounds:
            raise ValueError("missing original SLO table")
        raw_prices=args.prices.read_bytes()
        data=json.loads(raw_prices)
        prices=SlotPrices(data)
        raw_bounds=args.bounds.read_bytes()
        bounds=json.loads(raw_bounds)
        if bounds["manifest_sha256"]!=hashlib.sha256(raw).hexdigest():
            raise ValueError("SLO table uses different requests")
        table={(c["depth"],c["upper"],c["slo"]):c for p in bounds["panels"] if p["model"]=="ouro"
               for c in p["deadline_table"]}
        rows=[]
        for length,mode in ((512,"greedy"),(1024,"sampling"),(2048,"greedy")):
            pool=[r for r in manifest["requests"] if r["split"]=="development" and r["ouro_depth"]==4
                  and r["mode"]==mode and r not in rows and r["models"]["ouro"]["tokens"]+16<=2048]
            rows.append(min(pool,key=lambda r:(abs(r["models"]["ouro"]["tokens"]-length),r["row"])))
        wanted=[6638,2702,6617]
        if set(data["shallow"]["excluded"])!=set(wanted):
            raise ValueError("evaluation requests must be excluded from the acceptance calibration")
        config=dict(slot_prices_sha256=hashlib.sha256(raw_prices).hexdigest(),
                    bounds_sha256=hashlib.sha256(raw_bounds).hexdigest())
        arms=("cdb","binary2","static","uniform","generic","margin")
        rounds=(arms,tuple(reversed(arms)))
    else:
        rows=[r for _,r in select_requests(manifest["requests"],[512]) if r["ouro_depth"]==4]
        wanted=[6638,6626]
        rounds=(("cdb","pipeline","blocks2"),)
    if [r["row"] for r in rows] != wanted:
        raise ValueError("registered requests changed")
    torch.musa.set_per_process_memory_fraction(42*2**30/torch.musa.get_device_properties(0).total_memory)
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",model="ouro",depth=4,group=[r["row"] for r in rows],
             manifest_sha256=hashlib.sha256(raw).hexdigest(),token_id_sha256=manifest["token_cache_sha256"],
             limit=16, max_shallow_width=8, max_deep_width=8, max_physical_width=16,
             torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name(0), attention_layout=args.attention_layout,
             rounds=rounds,**config,
             scope="Closed decode; each arm starts after the same actual native prefills. Audits after timing.")
        model,_,source = load_ouro(args.model_dir,"musa")
        model.config.total_ut_steps = model.model.total_ut_steps = 4
        eos = model.config.eos_token_id
        stops = {eos} if isinstance(eos,int) else set(eos or [])
        bank = OuroStore(model,[r["models"]["ouro"]["tokens"]+16 for r in rows],4)
        cohort = []
        for slot,row in enumerate(rows):
            prompt = ids[str(row["row"])]["ouro"]
            if token_sha(prompt) != row["models"]["ouro"]["sha256"]:
                raise ValueError("unexpected native prompt")
            info = prepare(model,row,prompt,row["mode"],16,retain_kv_reference=True)
            if prices is not None:
                upper=next(n for n in (512,1024,2048,4096) if len(prompt)<=n)
                info["itl_ns"]=table[4,upper,row["slo"]]["itl_ns"]
            bank.seed(slot,info.pop("prefix"),len(prompt))
            cohort.append((prompt,info))
            emit(kind="reference",row=row["row"],length=len(prompt),mode=row["mode"],seed=row["seed"],
                 native_prefill_ms=info["prefill_ttft_ms"],eos=sorted(stops),itl_ns=info.get("itl_ns"),
                 words=info["words"],logits=info["logits"],kv=info["kv"])
        programs = {}
        for block,order in enumerate(rounds):
            def emit_arm(**fields):
                emit(block=block,**fields)
            for arm in order:
                if not run_arm(model,source,bank,programs,cohort,stops,arm,args.attention_layout,emit_arm,prices=prices):
                    raise ValueError(f"{arm} changed native state")
        emit(kind="complete", peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir","manifest","tokens","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--attention-layout",choices=("shared_gather","causal_block"),default="causal_block")
    p.add_argument("--prices",type=Path)
    p.add_argument("--bounds",type=Path)
    main(p.parse_args())
