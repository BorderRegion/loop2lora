"""Certify overlap and overhead budgets for fixed physical dispatch orders with bounded publication queues."""

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_role_prices import OUT, cohorts, fast_prices, history_fee, read_inputs


PPM=10**6


@dataclass(frozen=True)
class Edge:
    source: int
    dest: int
    fixed: int
    saving: int = 0
    packets: int = 0
    joint: int = 0
    long_packets: int = 0


def network(witness,offers,refs,tapes,end,pref,core,head,fees,history_tariffs=None):
    rows=witness["group"]
    order=witness["actions"]
    programs=witness["programs"]
    by_id={o.row:o for o in offers}
    edges=[]
    output_events={rid:[] for rid in rows}
    counters=[0]*len(rows)
    roots=[0]*len(rows)
    pending=[None]*len(rows)
    visits=[0]*len(rows)
    started=set()
    for t,(_,_,selected) in enumerate(order,1):
        drafts=width=projections=cost=0
        histories=[]
        for i in selected:
            rid=rows[i]
            o=by_id[rid]
            op,w,out,h=programs[i][counters[i]]
            counters[i]+=1
            if op=="prefill":
                assert len(selected)==1 and rid not in started and (w,out,h)==(0,1,0)
                started.add(rid)
                cost=pref[rid]
                edges.append(Edge(0,t,o.release+cost))
            elif op=="draft":
                assert rid in started and pending[i] is None and visits[i]==0 and (w,out,h)==(13,0,13)
                drafts+=1
                histories.append(refs[rid]["prompt_length"]+roots[i])
                pending[i]=tapes[rid][roots[i]][0]
            else:
                assert op=="verify" and rid in started
                width+=w
                visits[i]+=1
                if visits[i]==o.depth:
                    assert h==w==out
                    gold=refs[rid]["words"][roots[i]+1:roots[i]+out+1]
                    assert len(gold)==out
                    if out>1:
                        assert pending[i][:out-1]==gold[:-1]
                    roots[i]+=out
                    pending[i],visits[i]=None,0
                else:
                    assert h==out==0
            projections+=h
            output_events[rid].extend([t]*out)
        draft_ns=history_fee(fees,histories,history_tariffs)
        cost+=draft_ns+core[width]+head[projections]
        edges.append(Edge(t-1,t,cost,min(draft_ns,core[width]),drafts,int(drafts>0 and width>0),
                          sum(length>2048 for length in histories)))
    assert all(n==len(p) for n,p in zip(counters,programs,strict=True))
    upper={len(order):end}
    nodes=len(order)+1
    for rid in rows:
        o=by_id[rid]
        generated=output_events[rid]
        assert len(generated)==len(refs[rid]["words"])
        first=nodes
        nodes+=len(generated)
        upper[first]=o.first_due
        upper[nodes-1]=min(upper.get(nodes-1,end),end)
        for j,event in enumerate(generated):
            sent=first+j
            edges.append(Edge(event,sent,0))
            if j:
                edges.append(Edge(sent-1,sent,0))
                edges.append(Edge(sent,sent-1,-o.gap))
            # E219's publisher immediately emits when adding the 32nd pending
            # token. At most 31 ready tokens can remain after a simultaneous block.
            if j>=31:
                edges.append(Edge(sent-31,event,0))
    return nodes,edges,upper


def feasible(net,alpha,tax=0,charge="packets"):
    """Exact integer difference constraints; return times or a strict path/cycle certificate."""
    n,edges,upper=net
    weights=[PPM*(e.fixed+tax*getattr(e,charge))-alpha*e.saving for e in edges]
    adjacent=[[] for _ in range(n)]
    for idx,e in enumerate(edges):
        adjacent[e.source].append((e.dest,idx))
    dist=[0]*n
    history=[None]*n
    length=[0]*n
    queue=deque(range(n))
    queued=set(range(n))
    def unwrap(trail):
        result=[]
        while trail is not None:
            trail,idx=trail
            result.append(idx)
        return list(reversed(result))
    while queue:
        u=queue.popleft()
        queued.remove(u)
        for v,idx in adjacent[u]:
            t=dist[u]+weights[idx]
            if t<=dist[v]:
                continue
            dist[v]=t
            history[v]=(history[u],idx)
            length[v]=length[u]+1
            if v in upper and t>upper[v]*PPM:
                path=unwrap(history[v])
                assert sum(weights[i] for i in path)>upper[v]*PPM
                return False,dict(kind="exceeded",node=v,edges=path)
            if length[v]>=n:
                path=unwrap(history[v])
                seen={}
                for j,i in enumerate(path):
                    seen.setdefault(edges[i].source,j)
                    if edges[i].dest in seen:
                        cycle=path[seen[edges[i].dest]:j+1]
                        assert sum(weights[k] for k in cycle)>0
                        return False,dict(kind="cycle",edges=cycle)
            if v not in queued:
                queued.add(v)
                queue.append(v)
    assert all(dist[e.dest]>=dist[e.source]+w for e,w in zip(edges,weights,strict=True))
    assert all(dist[v]<=t*PPM for v,t in upper.items())
    return True,dist


def first_overlap(net):
    lo,hi=-1,PPM
    assert feasible(net,hi)[0]
    while hi-lo>1:
        mid=(lo+hi)//2
        if feasible(net,mid)[0]:
            hi=mid
        else:
            lo=mid
    return hi,feasible(net,hi)[1],None if hi==0 else feasible(net,hi-1)[1]


def largest_tax(net,alpha,charge):
    lo,hi=0,1_000_000
    assert feasible(net,alpha,0,charge)[0]
    while feasible(net,alpha,hi,charge)[0]:
        hi*=2
        if hi>10**10:
            raise ValueError("no charged event in this trace")
    while hi-lo>1:
        mid=(hi+lo)//2
        if feasible(net,alpha,mid,charge)[0]:
            lo=mid
        else:
            hi=mid
    return dict(ns=lo,feasible_clock_scaled_ns=feasible(net,alpha,lo,charge)[1],
                next_ns_rejection=feasible(net,alpha,lo+1,charge)[1])


def main(output,by_history):
    refs,tapes,_=read_inputs()
    panels,core,head=cohorts(refs)
    profiles=fast_prices()[0]
    fees=profiles["fastest"]
    source=OUT/("history-witnesses.json" if by_history else "witnesses.json")
    plans=json.loads(source.read_bytes())["panels"]
    result={}
    for label,offers,end,_,pref in panels[:2]:
        for mode in ("split","overlap"):
            key=label+"/"+mode
            result[key]=[]
            for w in plans[key]:
                if "clients" not in w or not all(c["passed"] for c in w["clients"]):
                    continue
                net=network(w,offers,refs,tapes,end,pref,core,head,fees,profiles if by_history else None)
                alpha,times,rejection=first_overlap(net)
                initial=0 if mode=="split" else PPM
                assert alpha<=initial
                events=[e for e in net[1] if e.packets or e.joint]
                known=network(w,offers,refs,tapes,end,pref,core,head,fees,history_tariffs=profiles)
                feasible_history,history_proof=feasible(known,initial)
                result[key].append(dict(group=w["group"],nodes=net[0],constraints=len(net[1]),
                    draft_packets=sum(e.packets for e in events),joint_actions=sum(e.joint for e in events),
                    ideal_savings_ns=sum(e.saving for e in events),minimum_overlap_ppm=alpha,
                    feasible_clock_scaled_ns=times,one_ppm_below=rejection,
                    known_length_quotes=dict(feasible=feasible_history,witness=history_proof),
                    extra_per_packet_at_original_price=largest_tax(net,initial,"packets"),
                    long_packets=sum(e.long_packets for e in events),
                    extra_per_unpriced_long_packet=largest_tax(net,initial,"long_packets")
                    if any(e.long_packets for e in events) else None,
                    extra_per_joint_at_full_overlap=largest_tax(net,PPM,"joint") if any(e.joint for e in events) else None))
    with output.open("x") as f:
        json.dump(dict(source=digest(source),time_scale=PPM,panels=result,
            scope="Fixed dispatch order, retimed with original arrivals, handback, all client deadlines "
                  "and at most 31 tokens retained after a burst. Alpha is the fraction of the smaller role cost "
                  "hidden in a joint action. Extra time is charged per specified event."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--by-history",action="store_true")
    args=p.parse_args()
    main(args.output,args.by_history)
