"""Check interleavings backwards, verify the clients' clocks and audit arbitrary-order interval exclusions."""
import argparse
from collections import Counter, defaultdict
import ctypes
import gzip
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_insertion_align import native_program, pack, single_program
from elastic_insertion_clock import PANELS, Panel, inputs
from elastic_insertion_donor import DONOR, GUEST, programs as donor_programs
from elastic_insertion_reorder import contracts
from elastic_source_audit import ancestry
from elastic_source_program import compile_program
from elastic_whole_audit import independent_prefix, public_clock
from elastic_whole_inputs import outcome


def read_json(path):
    return json.loads(path.read_bytes())


def read_paths(base, name, keys):
    with gzip.open(base / (name + "-actions.jsonl.gz"), "rt") as f:
        rows = [json.loads(line) for line in f]
    out = {tuple(v[:keys]):v[keys:] for v in rows}
    assert len(out) == len(rows)
    return out


class Backward:
    def __init__(self, lib, panel):
        self.fn = ctypes.CDLL(str(lib.resolve())).latest_calendar
        array = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        self.fn.argtypes = [array,ctypes.c_int]*3 + [array,array,ctypes.c_int,ctypes.c_int]
        self.fn.restype = ctypes.c_int64
        self.core = np.asarray(panel.core, dtype=np.int64)
        self.head = np.asarray(panel.head, dtype=np.int64)

    def latest(self, seq, mode, refund=0):
        args = []
        for s in (*seq, *([()]*(3-len(seq)))):
            args.extend([pack(s), len(s)])
        return self.fn(*args, self.core, self.head, mode, refund)


def check_path(seq, masks, ends, p, mode, refund, limits, lengths, rec, tail=()):
    steps = [iter(s) for s in seq]
    ready = defaultdict(list)
    prefills, stats = {}, Counter()
    last = 0
    for tick, (bits, end) in enumerate(zip(masks, ends, strict=False)):
        assert bits and bits < 1<<len(seq)
        work = [(i,next(steps[i])) for i in range(len(seq)) if bits & (1<<i)]
        target = [(i,o) for i,o in work if o.kind == 1]
        draft = [o for _,o in work if o.kind == 2]
        first = [o for _,o in work if o.kind == 0]
        heads = sum(o.heads for _,o in work)
        total_width = sum(o.width for _,o in work)
        assert total_width <= 64 and heads <= 64 and len(draft) <= 1
        if len(work) > 1:
            assert mode and not first
            stats["joint_target_ticks" if not draft else "joint_draft_ticks"] += 1
        if draft and target:
            assert mode == 2
        if first:
            op, = first
            r, = op.output
            assert len(work) == 1 and op.body == p.pref[r] and op.release == p.by[r].release and r not in prefills
            prefills[r] = end - op.body
        width = sum(o.width for _,o in target)
        saved = sum(o.body * refund // 10**6 for i,o in target if i == 0)
        other = sum(o.width for i,o in target if i != 0)
        body = max(p.core[width]-saved, p.core[other], draft[0].body if draft else 0)
        cost = body + p.head[heads] + sum(o.body for o in first)
        assert end >= max(last, *(o.release for _,o in work)) + cost
        assert all(end <= o.latest for _,o in work)
        if draft and target:
            stats["overlap_body_ns"] += min(draft[0].body,p.core[width])
            stats["combined_head_credit_ns"] += p.head[draft[0].heads]+p.head[heads-draft[0].heads]-p.head[heads]
        for _,op in work:
            for r in op.output:
                ready[r].append(end)
        last = end
    assert all(next(it,None) is None for it in steps)
    cursor = len(masks)
    for r in tail:
        end = ends[cursor]
        assert end >= max(last,p.by[r].release)+p.pref[r]
        prefills[r] = end-p.pref[r]
        ready[r].append(end)
        last = end
        cursor += 1
        for i in range(1,(lengths[r]-1)*p.by[r].depth+1):
            terminal = i % p.by[r].depth == 0
            end = ends[cursor]
            assert end >= last+p.core[1]+p.head[int(terminal)]
            if terminal:
                ready[r].append(end)
            last = end
            cursor += 1
    assert cursor == len(ends) and last == rec["drain_ns"] and set(prefills) == set(lengths) == set(ready)
    clients = {}
    for r, ts in ready.items():
        assert len(ts) == lengths[r]
        _, d = public_clock(limits.get(r,p.by[r]),ts)
        assert d["peak"] <= 32 and (r not in limits or d["passed"])
        d["passed"] = d["first"] <= p.by[r].first_due and d["max_gap"] <= p.by[r].gap
        assert d == rec["clients"][str(r)]
        clients[r] = d
    sizes = {s["depth"]:s for s in p.capacity["models"]["ouro"]}
    memory = sizes[4]["bf16_known_resident_weight_bytes"] + sum((p.by[r].prompt+p.by[r].cap) *
             sizes[p.by[r].depth]["full_kv_bytes_per_position"] for r in lengths)
    assert memory <= p.capacity["memory_cap_bytes"]
    if "prefill_start" in rec:
        assert prefills == {int(k):v for k,v in rec["prefill_start"].items()} and memory == rec["all_reserved_bytes"]
    else:
        assert memory == rec["target_weights_and_all_reserved_kv"]
        for k in ("overlap_body_ns","combined_head_credit_ns","joint_draft_ticks"):
            assert rec[k] == stats[k]
    return dict(passed=sorted(r for r,v in clients.items() if v["passed"]), drain_ns=last,
                calendar_ticks=cursor, prefill_start=prefills, **stats)


def masked_ancestry(p, r):
    trace = compile_program(p.by[r],p.refs[r],p.tapes[r],None,"mask",p.core,p.head,p.profiles,"2048_tail")
    ancestry(trace,p.refs[r],p.tapes[r],None)
    histories = [a.history for a in trace if a.kind == "draft"]
    return dict(words=len(p.refs[r]["words"]),drafts=len(histories),beyond_2048=sum(t>2048 for t in histories))


def audit_schedules(base, reverse, panels):
    counts, sources, example = Counter(), {}, {}
    schedules = read_paths(base,"programs",2)
    for key, records in read_json(base/"programs.json")["panels"].items():
        name, _, keep = key.rpartition("/")
        p = panels[name]
        dp = Backward(reverse,p)
        fair = keep == "protect_prior_late"
        limits = {r:o for r,o in contracts(p,fair).items() if r in (p.admitted if fair else p.protected)}
        old = native_program(p.rec["actions"],p,limits,1)
        for tag, rec in records.items():
            row,src,world,m = tag.split("/")
            r, mode = int(row), int(m)
            n = p.by[r].cap if world == "public" else len(p.refs[r]["words"])
            if src == "mask" and r not in sources:
                sources[r] = masked_ancestry(p,r)
            ctr = limits|{r:p.by[r]}
            seq = [old,single_program(p,p.by[r],n,src,ctr,1)]
            assert (dp.latest(seq,mode) >= 0) == (rec["status"] != "excluded_even_with_absolute_deadlines")
            counts["program_decisions"] += 1
            if rec["status"] == "paid_calendar":
                action, clock = schedules.pop((key,tag))
                check_path(seq,action,clock,p,mode,0,ctr,{i:p.by[i].cap for i in p.admitted}|{r:n},rec)
                counts["program_paths"] += 1
    assert not schedules
    p = panels["q3/history"]
    dp = Backward(reverse,p)
    ctr = {r:p.by[r] for r in p.protected}
    old = native_program(p.rec["actions"],p,ctr,1)
    schedules = read_paths(base,"discount",3)
    for key, group in read_json(base/"discount.json")["panels"].items():
        src,m = key.split("/")
        mode = int(m)
        for row, rec in group["rows"].items():
            r = int(row)
            limits = ctr|{r:p.by[r]}
            if src == "mask" and r not in sources:
                sources[r] = masked_ancestry(p,r)
            seq = [old,single_program(p,p.by[r],rec["words"],src,limits,1)]
            if "excluded_at_ppm" in rec:
                assert dp.latest(seq,mode,rec["excluded_at_ppm"]) < 0
                counts["discount_exclusions"] += 1
                continue
            x = rec["first_absolute_ppm"]
            assert dp.latest(seq,mode,x) >= 0 and (x == 0 or dp.latest(seq,mode,x-1) < 0)
            counts["discount_thresholds"] += 1
            if rec["finite_buffer"]:
                action, clock = schedules.pop((key,r,x))
                check_path(seq,action,clock,p,mode,x,limits,{i:p.by[i].cap for i in p.admitted}|{r:rec["words"]},rec["calendar"])
                counts["discount_paths"] += 1
    assert not schedules
    schedules = read_paths(base,"donor",1)
    for key, rec in read_json(base/"donor.json")["panels"].items():
        q, tariff, world, keep, src, m = key.split("/")
        p = panels[q+"/"+tariff]
        dp = Backward(reverse,p)
        mode = int(m)
        seq,limits,lengths = donor_programs(p,world,keep,src)
        if src == "mask" and DONOR not in sources:
            sources[DONOR] = masked_ancestry(p,DONOR)
        assert (dp.latest(seq,mode) >= 0) == (rec["status"] != "excluded_even_with_absolute_deadlines")
        counts["donor_decisions"] += 1
        if rec["status"] == "paid_calendar":
            action, clock = schedules.pop((key,))
            stats = check_path(seq,action,clock,p,mode,0,limits,lengths,rec,
                               sorted(p.admitted-p.protected) if keep=="tail" else ())
            counts["donor_paths"] += 1
            if key == "q3/history/cap/fair/native/1":
                example = stats
    assert not schedules
    return dict(counts=counts,mask_native_ancestry=sources,ordinary_six=example)


def audit_orders(data, p):
    count = Counter()
    surviving = Counter()
    for row, study in data.items():
        group = p.protected|{int(row)}
        orders = {}
        for order in permutations(sorted(group)):
            now = 0
            windows = {}
            for r in order:
                o = p.by[r]
                t = max(o.release,now)
                now = t+p.pref[r]
                if now > o.first_due:
                    break
                windows[r] = [t,now]
            else:
                latest = 10**21
                for r in reversed(order):
                    latest = min(latest,p.by[r].first_due)-p.pref[r]
                    assert latest >= windows[r][0]
                    windows[r].extend([latest,latest+p.pref[r]])
                orders[order] = windows
        assert set(orders) == set(map(tuple,study["orders"]))
        count["candidate_rows"] += 1
        count["feasible_prefill_orders"] += len(orders)
        for world, caps in study["worlds"].items():
            lengths = {r:outcome(p.by[r],p.refs,world) for r in group}
            for width, cuts in caps.items():
                w = int(width)
                unit = min(p.core[k]//k for k in range(1,w+1))
                if any(c is None for c in cuts):
                    surviving[world+"/"+width] += 1
                for order, cut in zip(study["orders"],cuts,strict=True):
                    if cut is None:
                        continue
                    a,b = cut["interval"]
                    windows = orders[tuple(order)]
                    occ = 0
                    for e0,e1,l0,l1 in windows.values():
                        overlap = lambda x,y:max(0,min(y,b)-max(x,a))
                        occ += min(overlap(e0,e1),overlap(l0,l1))
                    assert occ == cut["prefill_ns"]
                    demand = 0
                    for r in cut["pinned"]:
                        o, n = p.by[r], lengths[r]
                        if cut["kind"] == "aggregate":
                            work = [j*o.depth*unit for j in range(n)]
                        elif w == 1:
                            work = [j*o.depth*p.core[1] for j in range(n)]
                        else:
                            work = independent_prefix(o,n,None,None,p.core,None,"critical")
                        demand += max([0]+[t-max(0,o.first_due+j*o.gap-b)-max(0,a-windows[r][1])
                                           for j,t in enumerate(work)])
                    rate = 10**6 if cut["kind"] == "sequential" else max(
                        (k*unit*10**6+p.core[k]-1)//p.core[k] for k in range(1,min(64,w*len(cut["pinned"]))+1))
                    excess = demand*10**6-(b-a-occ)*rate
                    assert (demand,rate,excess) == (cut["demand_ns"],cut["rate_ppm"],cut["excess_scaled"]) and excess > 0
                    count["certificates"] += 1
    return dict(counts=count,not_excluded=surviving)


def ordinary_witnesses(base,panels):
    n=0
    for label in ("reorder","cohorts","substitute","alternatives"):
        report = read_json(base / (("admit" if label=="substitute" else label)+".json"))
        with gzip.open(base / (label+"-actions.jsonl.gz"),"rt") as log:
            for line in log:
                row = json.loads(line)
                p = panels[row[0]]
                if label=="substitute":
                    _,k,group,acts = row
                    rec = report["substitution"][p.name][str(k)]
                    fair=False
                elif label=="alternatives":
                    _,world,k,group,acts=row
                    rec=report["panels"][p.name+"/"+world][str(k)]
                    fair=False
                else:
                    _,keep,group,world,acts=row
                    records = report["panels"]
                    if label=="reorder":
                        rec=records[p.name][keep][str(group[0])]
                    else:
                        rec=records[p.name+"/"+keep][str(group[0])]
                    fair=keep=="protect_prior_late"
                limits=contracts(p,fair)
                v=Counter()
                ready={}
                last=0
                live=set()
                peak=0
                specs={s["depth"]:s for s in p.capacity["models"]["ouro"]}
                for tag,start,end,work in acts:
                    assert start>=last
                    if tag=="prefill":
                        assert work not in ready and start>=p.by[work].release and end-start==p.pref[work]
                        ready[work]=[end]
                        live.add(work)
                        peak=max(peak,specs[4]["bf16_known_resident_weight_bytes"]+sum(
                            (p.by[r].prompt+p.by[r].cap)*specs[p.by[r].depth]["full_kv_bytes_per_position"] for r in live))
                        if rec["clients"][str(work)]["words"]==1:
                            live.remove(work)
                    else:
                        assert tag=="core" and len(work)==len(set(work)) and set(work)<=live
                        heads=0
                        for r in work:
                            v[r]+=4
                            if v[r]%p.by[r].depth==0:
                                ready[r].append(end)
                                heads+=1
                                if len(ready[r])==rec["clients"][str(r)]["words"]:
                                    live.remove(r)
                        assert end-start==4*p.core[len(work)]+p.head[heads]
                    last=end
                assert not live and peak==rec["weight_and_reserved_kv_bytes"] and peak<=p.capacity["memory_cap_bytes"]
                assert last==rec["drain_ns"] and sorted(ready)==sorted(map(int,rec["clients"]))
                for r,ts in ready.items():
                    _,c=public_clock(limits[r],ts)
                    passed=c["first"]<=p.by[r].first_due and c["max_gap"]<=p.by[r].gap
                    z=rec["clients"][str(r)]
                    assert (z["words"],z["ready_first"],z["first"],z["last"],z["max_gap"],z["buffer"],z["passed"])==(
                        len(ts),ts[0],c["first"],c["last"],c["max_gap"],c["peak"],passed)
                n+=1
    return n


def main(base,reverse,output):
    shared=inputs()
    panels={k:Panel(k,shared) for k in PANELS}
    records=audit_schedules(base,reverse,panels)
    orders=read_json(base/"orders.json")["panels"]
    records["all_prefill_orders"]={k:audit_orders(orders[k],p) for k,p in panels.items()}
    records["four_loop_native_witnesses"]=ordinary_witnesses(base,panels)
    records["source_hashes"]={p.name:digest(p) for p in sorted(base.glob("*.json")) if p.name in (
        "clock.json","relax.json","prefix.json","orders.json","discount.json","programs.json","donor.json","admit.json","clock-audit.json")}
    with output.open("x") as f:
        json.dump(records,f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("base","reverse","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.base,args.reverse,args.output)
