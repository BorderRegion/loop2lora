"""Search for a constructive schedule with the first correct input in a specified candidate set."""

import argparse
from dataclasses import dataclass
from itertools import accumulate,combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_arrival_schedule import costs,prefill_prices
from elastic_entry_sources import entry_span
from elastic_entry_wave import buffered_delivery,choose


@dataclass
class PathClock:
    offer: object
    prefill: int
    cells: list
    reads: list
    outputs: list
    due: list
    latest: list
    rem_work: list
    rem_reads: list
    rem_iso: list


def lane(o,end,ev,source,pref,core,head):
    delays=[0 if source=="given" or e.get(source,False) else e["shallow"] for e in ev]
    starts=[0]
    for i,d in enumerate(delays[:-1],1):
        starts.append(max(starts[-1]+d,starts[i-2]+o.depth if i>=2 else 0))
    H=entry_span(delays,o.depth)
    cells=[0]*H
    reads=[0]*H
    outputs=[[] for _ in cells]
    for i,s in enumerate(starts):
        for t in range(s,s+o.depth):
            cells[t]+=1
        last=s+o.depth-1
        reads[last]+=1
        outputs[last].append(i+1)
        if i+1<len(starts) and delays[i]>0 and starts[i+1]<s+o.depth:
            reads[s+delays[i]-1]+=1
    assert min(cells)>=1 and max(cells)<=2 and sum(cells)==len(ev)*o.depth
    # State 0 starts a prefill, state 1 starts the first local Core visit.
    cells=[0,*cells];reads=[0,*reads];outputs=[[0],*outputs]
    due=[min([end]+[o.first_due+i*o.gap for i in out]) for out in outputs]
    durations=[pref]+[core[w]+head[h] for w,h in zip(cells[1:],reads[1:],strict=True)]
    latest=[end]*(len(durations)+1)
    for i in reversed(range(len(durations))):
        latest[i]=min(latest[i+1],due[i])-durations[i]
    def remaining(seq):
        return list(reversed(list(accumulate(reversed(seq),initial=0))))
    return PathClock(o,pref,cells,reads,outputs,due,latest,remaining(cells),remaining(reads),remaining(durations))


def choices(lanes,state,now,core,head):
    active=[]
    for i,(l,pos) in enumerate(zip(lanes,state,strict=True)):
        if pos==0:
            # Waiting until this release is legal, even if an in-flight stream has work.
            finish=max(now,l.offer.release)+l.prefill
            if finish<=l.due[0]:
                yield (i,),finish
        elif pos<len(l.cells):
            active.append(i)
    for n in range(len(active),0,-1):
        for batch in combinations(active,n):
            w=sum(lanes[i].cells[state[i]] for i in batch)
            h=sum(lanes[i].reads[state[i]] for i in batch)
            finish=now+core[w]+head[h]
            if all(finish<=lanes[i].due[state[i]] for i in batch):
                yield batch,finish


def witness(lanes,history,core,head,end):
    pos=[0]*len(lanes)
    now=lanes[0].offer.release
    ready=[[] for _ in lanes]
    peaks=[]
    for batch,stored_time in history:
        for i in batch:
            assert pos[i]<len(lanes[i].cells)
        if any(pos[i]==0 for i in batch):
            i,=batch
            now=max(now,lanes[i].offer.release)+lanes[i].prefill
        else:
            now+=core[sum(lanes[i].cells[pos[i]] for i in batch)]+head[sum(lanes[i].reads[pos[i]] for i in batch)]
        assert now==stored_time
        for i in batch:
            l=lanes[i]
            for j in l.outputs[pos[i]]:
                assert j==len(ready[i]) and now<=l.offer.first_due+j*l.offer.gap
                ready[i].append(now)
            pos[i]+=1
    assert all(s==len(l.cells) for s,l in zip(pos,lanes,strict=True)) and now<=end
    clients=[]
    for l,r in zip(lanes,ready,strict=True):
        clocks,peak=buffered_delivery(r,l.offer)
        if clocks[0]>l.offer.first_due or any(b-a>l.offer.gap for a,b in zip(clocks,clocks[1:])):
            return None
        peaks.append(peak)
        clients.append(dict(row=l.offer.row,words=len(r),ready=r,delivery=clocks,peak_buffer=peak))
    return dict(end_ns=now,clients=clients,actions=history,max_buffer=max(peaks))


def search(lanes,core,head,end,beam):
    n=len(lanes)
    start=(0,)*n
    goal=tuple(len(l.cells) for l in lanes)
    times=[{} for _ in range(sum(goal)+1)]
    times[0][start]=(lanes[0].offer.release,None,())
    parent={}
    dropped=0
    count=0
    max_batch=2*n
    a=min((core[w]-core[1])//(w-1) for w in range(2,max_batch+1))
    b=core[1]-a
    h=min(head[w]//w for w in range(1,len(head)))
    def rank(item):
        state,(now,_,_)=item
        remaining=max(l.rem_iso[p] for l,p in zip(lanes,state,strict=True))
        shared=a*sum(l.rem_work[p] for l,p in zip(lanes,state,strict=True))
        shared+=b*max(len(l.cells)-max(1,p) for l,p in zip(lanes,state,strict=True))
        shared+=h*sum(l.rem_reads[p] for l,p in zip(lanes,state,strict=True))
        shared+=sum(l.prefill for l,p in zip(lanes,state,strict=True) if p==0)
        slack=min((l.latest[p]-max(now,l.offer.release) for l,p in zip(lanes,state,strict=True)
                   if p<len(l.cells)),default=end-now)
        return now+max(remaining,shared),-slack
    def save(state,now,old,batch):
        bucket=times[sum(state)]
        saved=bucket.get(state)
        if not saved or now<saved[0]:
            bucket[state]=(now,old,batch)
    for idx,bucket in enumerate(times):
        selected=sorted(bucket.items(),key=rank)[:beam]
        dropped+=len(bucket)-len(selected)
        for state,(now,old,batch) in selected:
            parent[state]=(old,batch,now)
            if state==goal:
                hist=[]
                while state!=start:
                    prev,batch,t=parent[state]
                    hist.append((batch,t))
                    state=prev
                admitted=witness(lanes,hist[::-1],core,head,end)
                return dict(witness=admitted,kept=count,discarded=dropped,
                            reached_last_native_output=True,buffered_all_met=admitted is not None)
            count+=1
            for action,t in choices(lanes,state,now,core,head):
                new=list(state)
                for i in action:
                    new[i]+=1
                if all(max(t,l.offer.release)<=l.latest[p] for l,p in zip(lanes,new,strict=True)):
                    save(tuple(new),t,state,action)
        times[idx]={}
    return dict(witness=None,kept=count,discarded=dropped)


def main(args):
    data=json.loads(args.bounds.read_bytes())
    events={int(k):v for k,v in data["events"].items()}
    for row in events.values():
        for e in row:
            e["available_picks"]=any(choose(e,s)==e["actual"] for s in ("copy","table","paid_table"))
            e["copy_correct"]=e["recent_id"]==e["actual"]
    offers,end,est,core,head=costs()
    a=[14119,14122,14124,14130]
    b=[14119,14123,14124,14127,14130]
    cases=[("paid_guest",a,s) for s in ("given","shallow_only","copy_correct","dict_pick","available_picks","union32")]
    cases.extend([("dev",b,"unlimited_dictionary"),("dev",b,"given")])
    with args.output.open("x",buffering=1) as stream:
        for label,ids,src in cases:
            pref=prefill_prices(label,est)
            lanes=[lane(o,end,events[o.row],src,pref[o.row],core,head) for o in offers if o.row in ids]
            trial=search(lanes,core,head,end,args.beam)
            entry=dict(label=label,group=ids,source=src,beam=args.beam,base_sha256=digest(args.bounds),**trial)
            stream.write(json.dumps(entry,separators=(",",":"))+"\n")
            print(label,src,trial["kept"],trial["discarded"],
                  trial["witness"]["end_ns"] if trial["witness"] else None,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bounds",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--beam",type=int,default=12)
    main(p.parse_args())
