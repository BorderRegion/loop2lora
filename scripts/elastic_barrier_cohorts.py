"""Find and independently price unrestricted-admission ordinary witnesses on the two original windows."""
import argparse
from collections import defaultdict
import ctypes
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elastic_insertion_clock import inputs
from elastic_insertion_reorder import booked_order, client_clock
from elastic_whole_audit import public_clock
from elastic_whole_inputs import CAPACITY, event_writer, full_window, outcome, prices


def audit_actions(panel, order, lengths, actions, quantum, openings=None):
    issued,ready={},{}
    resident=set()
    costs={d["depth"]:d for d in panel.capacity["models"]["ouro"]}
    now=peak=0
    for tag,start,end,who in actions:
        assert now<=start<end
        if tag in ("prefill","opening"):
            if tag=="opening":
                who,first,extra=who
                before,after,expected=openings[who]
                assert first==start+panel.pref[who]+before and end==first+after and extra==expected
            else:
                first,extra=end,0
                assert end-start==panel.pref[who]
            assert who in order and who not in issued and start>=panel.by[who].release
            issued[who],ready[who]=extra*panel.by[who].depth,[first]+[end]*extra
            resident.add(who)
            peak=max(peak,costs[4]["bf16_known_resident_weight_bytes"]+sum(
                (panel.by[r].prompt+panel.by[r].cap)*costs[panel.by[r].depth]["full_kv_bytes_per_position"]
                for r in resident))
            if lengths[who]==1+extra:
                resident.remove(who)
        else:
            assert len(who)==len(set(who)) and all(r in resident for r in who)
            terminals=0
            for r in who:
                issued[r]+=quantum
                if issued[r]%panel.by[r].depth==0:
                    ready[r].append(end)
                    terminals+=1
                    if len(ready[r])==lengths[r]:
                        resident.remove(r)
            assert end-start==quantum*panel.core[len(who)]+panel.head[terminals]
        now=end
    assert set(ready)==set(order) and not resident and peak<=panel.capacity["memory_cap_bytes"]
    clients={}
    for r in order:
        assert issued[r]==(lengths[r]-1)*panel.by[r].depth
        sent,info=public_clock(panel.by[r],ready[r])
        clients[r]=dict(words=len(sent),ready_first=ready[r][0],first=sent[0],last=sent[-1],
                        max_gap=info["max_gap"],buffer=info["peak"],passed=info["passed"])
    return dict(clients=clients,drain_ns=now,weight_and_reserved_kv_bytes=peak)


def search(panel, refs, candidates, solve, target, quantum, openings=None):
    by, pref = panel.by, panel.pref
    lengths = {r:outcome(by[r],refs,"cap") for r in candidates}
    core = np.asarray(panel.core, dtype=np.int64)
    head = np.asarray(panel.head, dtype=np.int64)
    empty=np.empty(0,dtype=np.int64)
    record = {r:(r,by[r].release,by[r].first_due,by[r].gap,pref[r],by[r].depth,lengths[r]) for r in candidates}
    solo = {r:pref[r]+(lengths[r]-1)*(by[r].depth*core[1]+head[1]) for r in candidates}
    if openings is not None:
        for r,(before,after,extra) in openings.items():
            if r in solo:
                solo[r]+=before+after-extra*(by[r].depth*core[1]+head[1])

    def simulate(order, packed, late, capacity, trace):
        if openings is None:
            return solve(packed,len(order),core,head,late,quantum,capacity,trace)
        start=np.ascontiguousarray([openings[r] for r in order],dtype=np.int64)
        return solve(packed,len(order),start,core,head,late,quantum,capacity,trace)

    @lru_cache(maxsize=None)
    def screen(group):
        earliest = tuple(sorted(group,key=lambda r:(by[r].first_due-pref[r],r)))
        orders = [group] if earliest==group else [group,earliest]
        for order in orders:
            a=np.ascontiguousarray([record[r] for r in order],dtype=np.int64)
            for late in (0,1):
                end=simulate(order,a,late,0,empty)
                if end>=0:
                    return end,order,bool(late)
        return None

    keep=[()]
    levels=[]
    best=None
    for n in range(1,target+1):
        valid={}
        for previous in keep:
            for r in candidates:
                if previous and r<=previous[-1]:
                    continue
                group=previous+(r,)
                result=screen(group)
                if result is not None:
                    valid[group]=result
        if not valid:
            break
        def rank(item):
            group, result = item
            return (result[0],sum(solo[r] for r in group),group)
        best_group,best=min(valid.items(),key=rank)
        levels.append(dict(size=n,positive_groups=len(valid),witness=list(best_group)))
        # Preserve different last arrival regions and depth counts. This beam
        # constructs positive examples only and supplies no upper bound.
        cells=defaultdict(list)
        for group,result in sorted(valid.items(),key=rank):
            k=((group[-1]-candidates[0])//4,sum(by[r].depth==8 for r in group))
            if len(cells[k])<2:
                cells[k].append(group)
        keep=[g for values in cells.values() for g in values]
    assert best is not None
    end,order,late=best
    selected={r:lengths[r] for r in order}
    packed=np.ascontiguousarray([record[r] for r in order],dtype=np.int64)
    cap=len(order)+sum((selected[r]-1)*by[r].depth//quantum for r in order)
    trace=np.zeros((cap,2),dtype=np.int64)
    assert simulate(order,packed,late,cap,trace)==end
    levels_paid=defaultdict(int)
    actions=[]
    for action,at in trace.tolist():
        if action==0:
            break
        if action<0:
            r=order[-action-1]
            if openings is None or openings[r]==(0,0,0):
                actions.append(["prefill",at-pref[r],at,r])
            else:
                before,after,extra=openings[r]
                actions.append(["opening",at-after-before-pref[r],at,[r,at-after,extra]])
        else:
            rows=[r for i,r in enumerate(order) if action&(1<<i)]
            for r in rows:
                levels_paid[r]+=quantum
            heads=sum(levels_paid[r]%by[r].depth==0 for r in rows)
            charge=quantum*panel.core[len(rows)]+panel.head[heads]
            actions.append(["core",at-charge,at,rows])
    assert actions[-1][2]==end
    clocks=audit_actions(panel,order,selected,actions,quantum,openings)
    if quantum==4 and openings is None:
        legacy=booked_order(panel,order,by,selected,late)
        assert legacy is not None and client_clock(legacy,panel,selected,by)==clocks
    assert all(c["passed"] for c in clocks["clients"].values())
    return dict(levels=levels,unique_groups_tried=screen.cache_info().misses,order=order,late=late,quantum=quantum,
                lengths=selected,clients=clocks),actions


def main(library, output):
    shared=inputs()
    refs, _, core, head, _, _, observed, _=shared
    buf=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    solve=ctypes.CDLL(str(library.resolve())).native_cohort
    solve.argtypes=[buf,ctypes.c_int,buf,buf,ctypes.c_int,ctypes.c_int,ctypes.c_int,buf]
    solve.restype=ctypes.c_int64
    data={}
    with event_writer(output.with_name("ordinary-actions.jsonl.gz")) as log:
        for q in (2,3):
            offers=full_window(q,1)
            panel=SimpleNamespace(by={o.row:o for o in offers},pref=prices(offers,observed,"paid"),
                                  core=core,head=head,capacity=json.loads(CAPACITY.read_bytes()))
            for mode in ("measured","full"):
                pool=[o.row for o in offers if (mode=="full" or o.row in observed)
                      and o.release+panel.pref[o.row]<=o.first_due]
                for quantum in (4,1):
                    key=f"q{q}/{mode}/loop{quantum}"
                    result,actions=search(panel,refs,pool,solve,9,quantum)
                    result["same_request_prefill"]=[r for r in result["order"] if r in observed]
                    result["fully_observed_eos_or_cap"]=[r for r in result["order"] if refs.get(r,{}).get("complete")]
                    data[key]=result
                    for action in actions:
                        log.write(json.dumps([key,*action],separators=(",",":"))+"\n")
    with output.open("x") as stream:
        json.dump(dict(panels=data,scope="Hindsight selection among 48 arrivals. Full completion up to the known EOS "
                  "or the public cap for unobserved endings. No speculative actions. Positive ordinary witnesses only."),
                  stream,separators=(",",":"))
        stream.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.library,args.output)
