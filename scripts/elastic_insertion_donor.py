"""Can actually speeding up an incumbent supply the sixth customer's prefill and full continuation?"""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_insertion_align import native_program, single_program, pack, evaluate, retime
from elastic_insertion_clock import Panel,inputs
from elastic_insertion_reorder import contracts
from elastic_insertion_prefix import trim
from elastic_whole_inputs import event_writer,outcome


DONOR,GUEST=16110,16145


def align(lib,programs,p,mode):
    call=ctypes.CDLL(str(Path(lib).resolve())).align_three
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    out=np.ctypeslib.ndpointer(dtype=np.uint8,ndim=1,flags="C_CONTIGUOUS")
    call.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr,ctypes.c_int,ptr,ptr,ctypes.c_int,out]
    call.restype=ctypes.c_int
    a,b,c=programs
    path=np.empty(len(a)+len(b)+len(c),dtype=np.uint8)
    count=call(pack(a),len(a),pack(b),len(b),pack(c),len(c),np.asarray(p.core,dtype=np.int64),
               np.asarray(p.head,dtype=np.int64),mode,path)
    return path[:count].tolist() if count else None


def programs(p,world,keep,source):
    sizes={r:(p.by[r].cap if world=="cap" else outcome(p.by[r],p.refs,"earliest")) for r in p.admitted}
    sizes[GUEST]=len(p.refs[GUEST]["words"])
    assert p.refs[GUEST]["words"]==[198,0] and p.refs[DONOR]["complete"]
    qualified=p.protected|{GUEST}
    if keep=="fair":
        qualified|=p.admitted
    contract={r:o for r,o in contracts(p,keep=="fair").items() if r in qualified}
    projected=trim(p,sizes)
    late=p.admitted-p.protected
    out=[]
    for b in projected.beats:
        rows=[r for r in b.rows if r!=DONOR and (keep!="tail" or r not in late)]
        if rows:
            out.append([b.kind,0,0,rows[0] if b.kind=="prefill" else rows])
    base=native_program(out,p,contract,1)
    donor=single_program(p,p.by[DONOR],sizes[DONOR],source,contract,1)
    guest=single_program(p,p.by[GUEST],sizes[GUEST],"native",contract,1)
    return (base,donor,guest),contract,sizes


def timeline_for(programs,choices,p,mode):
    index=[0,0,0]
    timeline=[]
    stats=dict(joint_draft_ticks=0,overlap_body_ns=0,combined_head_credit_ns=0,guest_prefill_ns=p.pref[GUEST])
    for mask in choices:
        ops=[]
        for i,seq in enumerate(programs):
            if mask&(1<<i):
                ops.append(seq[index[i]])
                index[i]+=1
        assert ops and (len(ops)==1 or (mode and all(o.kind for o in ops)))
        assert sum(o.width for o in ops)<=64
        target=sum(o.width for o in ops if o.kind==1)
        draft=sum(o.body for o in ops if o.kind==2)
        heads=sum(o.heads for o in ops)
        if target and draft:
            assert mode==2
            stats["joint_draft_ticks"]+=1
            stats["overlap_body_ns"]+=min(draft,p.core[target])
            stats["combined_head_credit_ns"]+=p.head[sum(o.heads for o in ops if o.kind==1)]+p.head[
                sum(o.heads for o in ops if o.kind==2)]-p.head[heads]
        body=sum(o.body for o in ops if o.kind==0)+max(p.core[target],draft)
        timeline.append((body+p.head[heads],max(o.release for o in ops),tuple(r for o in ops for r in o.output)))
    assert index==list(map(len,programs))
    return timeline,stats


def realize(p,world,keep,src,mode,path):
    seq,contract,sizes=programs(p,world,keep,src)
    trace,stats=timeline_for(seq,path,p,mode)
    if keep=="tail":
        for r in sorted(p.admitted-p.protected):
            ops=single_program(p,p.by[r],sizes[r],"native",{},1)
            trace.extend((o.body+p.head[o.heads],o.release,o.output) for o in ops)
    clock=[]
    now=0
    for ns,arrival,_ in trace:
        now=max(now,arrival)+ns
        clock.append(now)
    report=evaluate(trace,clock,p,contract,sizes)
    if report is None:
        clock=retime(trace,contract)
        if clock is None:
            return None
        report=evaluate(trace,clock,p,contract,sizes)
        assert report is not None
    spec={s["depth"]:s for s in p.capacity["models"]["ouro"]}
    memory=spec[4]["bf16_known_resident_weight_bytes"]+sum((p.by[r].prompt+p.by[r].cap)*
               spec[p.by[r].depth]["full_kv_bytes_per_position"] for r in sizes)
    # Additional merged-drafter weights/input/matrices are not in this target KV floor.
    assert memory<=p.capacity["memory_cap_bytes"]
    return report|stats|dict(target_weights_and_all_reserved_kv=memory),clock


def main(lib,discount,output):
    shared=inputs()
    panels={}
    with event_writer(output.with_name("donor-actions.jsonl.gz")) as log:
        for name in ("q3/history","q3/fresh"):
            p=Panel(name,shared)
            for world in ("cap","earliest"):
                for keep in (("contract","fair","tail") if name=="q3/history" else ("contract",)):
                    for src in ("native","mask","given2"):
                        seq,_,_=programs(p,world,keep,src)
                        for mode in ((0,1,2) if src=="mask" else (0,1)):
                            key=f"{name}/{world}/{keep}/{src}/{mode}"
                            path=align(lib,seq,p,mode)
                            if path is None:
                                panels[key]={"status":"excluded_even_with_absolute_deadlines"}
                                continue
                            solution=realize(p,world,keep,src,mode,path)
                            if solution is None:
                                panels[key]={"status":"absolute_path_only"}
                                continue
                            record,clock=solution
                            panels[key]=dict(status="paid_calendar",**record)
                            log.write(json.dumps([key,path,clock],separators=(",",":"))+"\n")
    with output.open("x") as f:
        json.dump(dict(source=digest(discount),donor=DONOR,guest=GUEST,panels=panels,
                       scope="All relative orders for three fixed programs. Other incumbent order stays projected. "
                       "Purchasing the masked drafter and sharing target rows are offered to the split and mixed arms. "
                       "Tail keeps a previously failed request's full work after draining foreground."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("lib","discount","output"):
        cli.add_argument(arg,type=Path)
    args=cli.parse_args()
    main(args.lib,args.discount,args.output)
