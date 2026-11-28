"""Exact surcharge for a fixed native event order while retiming delivery and all independent starts."""
import argparse
import gzip
from heapq import heappop, heappush
import json
from pathlib import Path
from types import SimpleNamespace

from elastic_barrier_cohorts import audit_actions
from elastic_insertion_clock import TemporalNetwork, inputs
from elastic_prefill_service import fixed_publications
from elastic_prefill_sources import read, write
from elastic_whole_inputs import CAPACITY, full_window, outcome, prices


INF=10**30
SCALE=1_000_000


def build(panel, actions, lengths, openings):
    g=TemporalNetwork()
    published=fixed_publications(panel,lengths,actions)
    visits={r:0 for r in lengths}
    outputs={r:[] for r in lengths}
    actions_at=[]
    invoice=[]
    prev=0
    for i,(kind,start,end,item) in enumerate(actions):
        s=g.vertex((i,"start"),start)
        e=g.vertex((i,"end"),end)
        g.bound(s,prev,0)
        if kind=="core":
            g.bound(s,e,end-start)
            g.bound(e,s,start-end)
            for r in item:
                visits[r]+=4
                if visits[r]%panel.by[r].depth==0:
                    outputs[r].append(e)
        else:
            r,first,n=item if kind=="opening" else (item,end,0)
            before,after,num=openings[r]
            assert first==start+panel.pref[r]+before and n==num and end==first+after
            f=e if first==end else g.vertex((i,"first"),first)
            g.bound(s,0,-panel.by[r].release)
            # Incoming work can idle before it starts. A first receipt at f
            # can always be realized by starting at f-P, provided f-s >= P.
            g.bound(f,s,-(first-start))
            if f!=e:
                g.bound(f,e,after)
                g.bound(e,f,-after)
            invoice.append((r,f,s,first-start))
            outputs[r].extend([f]+[e]*n)
        actions_at.append((s,e))
        prev=e
    for r,outputs_by_position in outputs.items():
        sends=[]
        for ready,t in zip(outputs_by_position,published[r],strict=True):
            s=g.vertex((r,"send",len(sends)),t)
            g.bound(s,ready,0)
            if sends:
                g.bound(s,sends[-1],0)
                g.bound(sends[-1],s,panel.by[r].gap)
            else:
                g.bound(0,s,panel.by[r].first_due)
            sends.append(s)
            if len(sends)>=32:
                g.bound(ready,sends[-32],0)
    return g,invoice,actions_at


def distances_into(g, targets):
    reverse=[[] for _ in g.edges]
    for i,edges in enumerate(g.edges):
        for j,cost in edges:
            reverse[j].append((i,cost))
    columns={}
    for dest in targets:
        dist=[INF]*len(g.edges)
        dist[dest]=0
        queue=[(0,dest)]
        while queue:
            d,i=heappop(queue)
            if dist[i]!=d:
                continue
            for j,w in reverse[i]:
                if d+w<dist[j]:
                    dist[j]=d+w
                    heappush(queue,(d+w,j))
        columns[dest]=[v+g.values[dest]-g.values[i] if v<INF else INF for i,v in enumerate(dist)]
    return columns


def negative_cycle(n, edges):
    potential=[0]*n
    pred=[None]*n
    for _ in range(n):
        last=None
        for u,v,w in edges:
            if potential[u]+w<potential[v]:
                potential[v]=potential[u]+w
                pred[v]=(u,v,w)
                last=v
        if last is None:
            return []
    for _ in range(n):
        last=pred[last][0]
    start=last
    cycle=[]
    while True:
        edge=pred[last]
        cycle.append(edge)
        last=edge[0]
        if last==start:
            break
    cycle.reverse()
    assert sum(x[2] for x in cycle)<0
    return cycle


def quote(panel,actions,lengths,openings,standalone):
    graph,invoice,actions_at=build(panel,actions,lengths,openings)
    special=sorted({0}|{v for _,f,s,_ in invoice for v in (f,s)})
    index={n:i for i,n in enumerate(special)}
    columns=distances_into(graph,special)
    base=[(index[u],index[v],columns[v][u]) for u in special for v in special if u!=v and columns[v][u]<INF]
    def charge(r,ppm):
        return (standalone[r]*ppm+SCALE-1)//SCALE
    def edges(ppm):
        return base+[(index[f],index[s],-d-charge(r,ppm)) for r,f,s,d in invoice]
    lo,hi=0,SCALE+1
    assert not negative_cycle(len(special),edges(lo))
    while hi-lo>1:
        mid=(hi+lo)//2
        if negative_cycle(len(special),edges(mid)):
            hi=mid
        else:
            lo=mid
    cycle=[] if lo==SCALE else negative_cycle(len(special),edges(lo+1))
    assert lo==SCALE or cycle
    # Reverse Bellman-Ford on the now feasible small graph yields all bounds
    # to the origin. A static path to its first changed edge lifts to the full graph.
    distance=[INF]*len(special)
    distance[index[0]]=0
    chosen=edges(lo)
    for _ in special:
        for u,v,w in chosen:
            if distance[v]<INF:
                distance[u]=min(distance[u],distance[v]+w)
    assert distance[index[0]]==0 and max(distance)<INF
    clock=[-min(columns[v][i]+distance[index[v]] for v in special) for i in range(len(graph.edges))]
    for u,adj in enumerate(graph.edges):
        for v,w in adj:
            assert clock[v]-clock[u]<=w+graph.values[v]-graph.values[u]
    assert all(clock[f]-clock[s]>=d+charge(r,lo) for r,f,s,d in invoice)
    paid={r:(a+charge(r,lo),b,n) for r,(a,b,n) in openings.items()}
    actual=[]
    for old,(_,e) in zip(actions,actions_at,strict=True):
        kind,start,end,item=old
        if kind=="core":
            actual.append([kind,clock[e]-(end-start),clock[e],item])
        else:
            r=item[0] if kind=="opening" else item
            before,after,n=paid[r]
            first=clock[e]-after
            actual.append(["opening",first-panel.pref[r]-before,clock[e],[r,first,n]])
    verified=audit_actions(panel,list(lengths),lengths,actual,4,paid)
    assert all(c["passed"] for c in verified["clients"].values())
    return dict(ppm=lo,standalone_ns=standalone,charged_ns={r:charge(r,lo) for r in openings},actions=actual,
                earned_at_first=openings,clock=verified,negative_cycle_at_next_ppm=[
                    (graph.names[special[u]],graph.names[special[v]],w) for u,v,w in cycle],
                negative_cycle_sum_ns=sum(e[2] for e in cycle))


def main(directory,quarter,output):
    q=quarter
    refs,_,core,head,_,_,observed,_=inputs()
    offers=full_window(q,1)
    p=SimpleNamespace(by={o.row:o for o in offers},pref=prices(offers,observed,"paid"),core=core,head=head,
                      capacity=read(CAPACITY))
    whole=read(directory/f"q{q}.json")["panels"]
    panels={}
    for mode in ("prompt","shallow","head_joint","head_after"):
        w=read(directory/f"v{q}-{mode}.json")["witness"]
        if w:
            panels["minimum-"+mode]=(w["actions"],{int(r):tuple(v) for r,v in w["openings"].items()},
                                     {int(r):x for r,x in w["separate_early_ns"].items()})
    key="perfect/prefill/3"
    with gzip.open(directory/f"q{q}-actions.jsonl.gz","rt") as f:
        actions=[v[1:] for line in f if (v:=json.loads(line))[0]==key]
    seen=whole[key]["opening"]
    panels["all-three"]=(actions,{int(r):(0,0,x["verified_successors"]) for r,x in seen.items()},
                         {int(r):x["separate_ns"] for r,x in seen.items()})
    result={}
    for label,(actions,opening,cost) in panels.items():
        lengths={r:outcome(p.by[r],refs,"cap") for r in opening}
        result[label]=quote(p,actions,lengths,opening,cost)
    write(output,dict(quarter=q,panels=result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("quarter",type=int,choices=(2,3))
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    main(a.directory,a.quarter,a.output)
