"""Price exact revival of nonresident history and follow buffered roots past their next output."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import median

from elastic_arrival_envelope import MANIFEST,records
from elastic_history_pressure import CAP,CURVES,ROOT,cohorts,pair,read,write
from elastic_history_service import saved


PEAK=100*10**12
PCIE=64*10**9
REAL_FILES=("ouro4-real-b32.jsonl","huginn16-real-b1.jsonl","huginn16-real-b8.jsonl",
            "ouro-cdb-hold2.jsonl","ouro-cdb-hold3.jsonl","ouro-uniform-open-hold2.jsonl",
            "ouro-margin-open-hold2.jsonl","ouro-layered-cdb-hold2.jsonl","huginn-native-hold3.jsonl",
            "huginn-raw-native-open.jsonl","huginn-slo-recovery.jsonl")
NATIVE_FILES=("huginn-native-slo.jsonl","huginn-slo-recovery.jsonl","huginn16-real-b1.jsonl",
              "huginn16-real-b8.jsonl","huginn-native-hold3.jsonl","huginn-raw-native-open.jsonl")


def mix(kv,room,base_flops,d,native,hidden):
    # y is native K+V bytes represented by an attention-input checkpoint.
    # Each BF16 scalar saved as K or V needs a d-dimensional dot product.
    per_byte=F(2*d-1,2)
    cross=(PEAK*(native*kv-room)-PCIE*base_flops)/(PEAK*(native-hidden)+PCIE*per_byte)
    y=max(F(0),min(F(kv),cross))
    def at(rebuilt):
        footprint=native*(kv-rebuilt)+hidden*rebuilt
        cold=max(F(0),footprint-room)
        ops=base_flops+per_byte*rebuilt
        return max(cold/PCIE,ops/PEAK),cold,ops
    best,cold,ops=at(y)
    assert best==min(at(a)[0] for a in (F(0),F(kv),y))
    # Adding the compute and transfer accounting inequalities is a lower
    # bound for every placement, including the two clipped corner solutions.
    bounds=[F(base_flops,PEAK),max(F(0),(hidden*kv-room)/PCIE),
            (native*kv-room+(native-hidden)*base_flops/per_byte)/(PCIE+(native-hidden)*PEAK/per_byte)]
    assert best==max(bounds)
    return dict(native_fraction=pair(native),hidden_fraction=pair(hidden),rebuilt_native_bytes=pair(y),
                transferred=pair(cold),flops=pair(ops),best_ns=pair(best*10**9),
                native_offload_only_ns=pair(at(F(0))[0]*10**9),all_checkpoint_ns=pair(at(F(kv))[0]*10**9))


def measured():
    result={}
    for name in REAL_FILES:
        stream=records(ROOT/name)
        complete=next((v for v in reversed(stream) if v["kind"]=="complete"),None)
        setup=stream[0]
        served=[r for r in stream if r["kind"]=="served"]
        complete_arms=[r for r in stream if r["kind"]=="arm" and not r.get("audit")]
        result[name]=dict(terminal_record=stream[-1]["kind"],has_complete=complete is not None,
            peak_reserved=(complete or stream[-1]).get("peak_reserved_bytes"),closed_rows=len(setup.get("rows",[]))
            if "concurrency" in setup or "capacities" in setup else None,
            timed_arms=[dict(window=a["window"],lanes=len(a["lanes"]),words_match=all(l["words_match"] for l in a["lanes"]),
                             failures=len(a["failures"])) for a in complete_arms],
            served=[r["row"] for r in served],errors=Counter(x["kind"] for x in stream if x["kind"] in ("failure","capacity_limited")))
    return result


def words_known(metadata):
    info={}
    for name in NATIVE_FILES:
        log=records(ROOT/name)
        for r in log:
            if r["kind"] in ("served","request"):
                records_here=[(r["row"],r["depth"],r["mode"],r["seed"],r["words"],r["eos"])]
            elif r["kind"]=="references":
                # These two closed Huginn arms used greedy verification. Only
                # join rows originally assigned greedy and the same depth.
                records_here=[(v["row"],log[0]["depth"],"greedy",metadata[v["row"]]["seed"],v["words"],[65505,65508])
                              for v in r["gold"]]
            else:
                continue
            for rid,dep,mode,seed,words,eos in records_here:
                m=metadata[rid]
                if (dep,mode,seed)!=(m["huginn_depth"],m["mode"],m["seed"]):
                    continue
                eos=eos if isinstance(eos,list) else [eos]
                assert not any(w in eos for w in words[:-1])
                done=words[-1] in eos or len(words)==m["output_budget"]
                lower=min(m["output_budget"],len(words)+(not done))
                # Independent prefill runs can differ. Keep complete observations
                # separately; use the shortest bound if the words disagree.
                info.setdefault(rid,[]).append(dict(source=name,words=words,lower=lower,done=done))
    minima={}
    for r,observations in info.items():
        longest=max(observations,key=lambda o:len(o["words"]))
        consistent=all(longest["words"][:len(o["words"])]==o["words"] for o in observations)
        lower=(max if consistent else min)(o["lower"] for o in observations)
        done=consistent and any(o["done"] for o in observations)
        minima[r]=dict(lower=lower,exact=done,prefix_consistent=consistent,
                       observations=[[o["source"],len(o["words"])] for o in observations])
    return minima


def packed_rate(model,stage,native):
    best=None
    for p in CURVES:
        if not p.name.startswith(model):
            continue
        for i,v in enumerate(records(p),1):
            if v["kind"]!="price" or v["stage"]!=stage:
                continue
            for mode,samples in v["event_host_ms"].items():
                if not samples or native and (v[mode+"_output_diff"]!=0 or v[mode+"_kv_diff"]!=0):
                    continue
                # Grant every live position in the profiled bucket as a useful
                # output, including later words of an oracle-correct chain.
                ns=int(median(t[1] for t in samples)*10**6)
                rate=F(ns,v["logical_w"])
                if best is None or rate<best[0]:
                    best=rate,dict(source=str(p),line=i,mode=mode,width=v["logical_w"],positions_per_kv=v["positions_per_kv"],ns=ns)
    return best


def demand_at_deadlines(rows,lengths,credit,per_word):
    events=Counter()
    for r in rows:
        for j in range(credit+1,lengths[r.row]):
            events[j*r.itl]+=1
    count=0
    first=None
    peak=(F(0),0,0)
    for t,n in sorted(events.items()):
        count+=n
        ratio=count*per_word/t
        if ratio>peak[0]:
            peak=(ratio,t,count)
        if not first and ratio>1:
            by={r.row:max(0,min(lengths[r.row]-1,t//r.itl)-credit) for r in rows}
            assert sum(by.values())==count
            first=dict(at_ns=t,required_new=count,by_row=by,min_time_ns=pair(count*per_word))
    return first,dict(ratio=pair(peak[0]),at_ns=peak[1],required_new=peak[2])


def main(directory):
    cap=read(CAP)
    topology=read(directory/"topology.json")
    series=cohorts()
    geometry={"huginn":5280,"ouro":2048}
    data={}
    for name,rows in series.items():
        if "/dev" not in name:
            continue
        family=name.split("/")[0]
        by={r.row:r for r in rows}
        model=next(v for v in cap["models"][family] if v["depth"]==rows[0].depth)
        weight=model["bf16_known_resident_weight_bytes"]
        room=cap["memory_cap_bytes"]-weight
        kv=sum(r.history(0) for r in rows)-saved(by,topology[family])
        old=next(v for v in cap["cohorts"]["panels"] if v["model"]==family and v["depth"]==model["depth"] and v["concurrency"]==32)
        assert kv+weight==old["prefix_shared_floor_bytes"]
        base=len(rows)*model["core_only_flop_floor_per_position"]
        data[name]=dict(kv=kv,weight=weight,room=room,required_bits_per_bf16=pair(F(16*room,kv)),
            loom_minimum_bytes=(11*kv+15)//16,raw_missing=max(0,kv-room),
            loom_missing=max(0,(11*kv+15)//16-room),projection_width=geometry[family],base_core_flops=base,
            resources={label:mix(kv,room,base,geometry[family],c,h) for label,c,h in (
                ("raw",F(1),F(1,2)),("loom_ideal",F(11,16),F(1,2)),("both_ideal",F(11,16),F(11,32)))})
    known=words_known({v["row"]:v for v in read(MANIFEST)["requests"]})
    schedules={}
    for exact in (True,False):
        prices={s:packed_rate("huginn",s,exact) for s in ("prelude","core","coda")}
        for name in ("huginn/dev16","huginn/dev32"):
            rows=series[name]
            depth=rows[0].depth
            per_word=sum(value*(depth if s=="core" else 1) for s,(value,_) in prices.items())
            lower={r.row:known.get(r.row,{}).get("lower",1) for r in rows}
            upper={r.row:lower[r.row] if known.get(r.row,{}).get("exact") else r.budget for r in rows}
            cases={}
            for c in (0,1,3):
                hi,upper_peak=demand_at_deadlines(rows,upper,c,per_word)
                cutoff=None
                first=None
                common_peak=None
                if hi:
                    lo,limit=1,max(upper.values())
                    while limit-lo>1:
                        m=(lo+limit)//2
                        if demand_at_deadlines(rows,{r:min(m,n) for r,n in upper.items()},c,per_word)[0]:
                            limit=m
                        else:
                            lo=m
                    cutoff=limit
                    first,common_peak=demand_at_deadlines(rows,{r:min(cutoff,n) for r,n in upper.items()},c,per_word)
                known_first,known_peak=demand_at_deadlines(rows,lower,c,per_word)
                cases[c]=dict(known_conflict=known_first,full_conflict=hi,known_peak=known_peak,full_peak=upper_peak,
                              minimum_common_length=cutoff,first_at_common_length=first,at_common_peak=common_peak)
            schedules[name+("/native" if exact else "/fast")]=dict(known_lengths=lower,upper_lengths=upper,
                known_next=sum(v>=2 for v in lower.values()),known_five=sum(v>=5 for v in lower.values()),
                ns_per_word=pair(per_word),unit_price={s:v for s,(_,v) in prices.items()},credits=cases)
    write(directory/"debt.json",dict(full_cohorts=data,device=measured(),native_source_lengths=known,renewal=schedules))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    main(cli.parse_args().directory)
