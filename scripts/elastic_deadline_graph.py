"""All viable verified block choices for one stream, and a joint replay of their dispatches."""
import ctypes
from dataclasses import dataclass

import numpy as np

from elastic_deadline_programs import INF, Calendars, bucket


@dataclass(frozen=True)
class Arc:
    source: int
    target: int
    kind: tuple
    due: int
    anchor: int
    emitted: int
    method: str


def graph(request, offer, horizon, detached=False):
    # Order vertices first by completed output count. Within an anchor put the draft before verification.
    vertices=[]
    moves=[]
    for i in range(horizon):
        root=("ready",i)
        paid=("bought",i)
        vertices.append(root)
        available=horizon-i
        free=min(available,1+offer["copy"][i])
        maximum=min(available,1+max(offer["mask"][i],offer["copy"][i]))
        if maximum>free:
            if detached:
                body=("draft_complete",i)
                vertices.append(body)
            vertices.append(paid)
            if detached:
                moves.append((root,body,(0,0,bucket(request.prompt+i)),INF,i,0,"buy"))
                moves.append((body,paid,(0,13,0),INF,i,0,"draft_read"))
            else:
                moves.append((root,paid,(0,13,bucket(request.prompt+i)),INF,i,0,"buy"))
        for w in range(1,maximum+1):
            parent=root if w<=free else paid
            method=("native" if w==1 else "copy") if w<=free else "mask"
            for level in range(1,request.depth+1):
                final=level==request.depth
                if final:
                    dest=("ready",i+w)
                else:
                    dest=("verify",i,w,level)
                    vertices.append(dest)
                price=(w,w if final else 0,0)
                due=request.first_due+(i+1)*request.gap if final else INF
                if final and detached:
                    read=("target_complete",i,w)
                    vertices.append(read)
                    moves.append((parent,read,(w,0,0),INF,i,0,method))
                    moves.append((read,dest,(0,w,0),due,i,w,method+"_read"))
                else:
                    moves.append((parent,dest,price,due,i,w if final else 0,method))
                parent=dest
    vertices.append(("ready",horizon))
    index={v:j for j,v in enumerate(vertices)}
    arcs=sorted((Arc(index[a],index[b],*extra) for a,b,*extra in moves),key=lambda arc:arc.source)
    return len(vertices),arcs


class FlexibleCalendars:
    def __init__(self, p, flexible, fixed):
        self.p=p
        self.tariffs=Calendars(p,fixed)
        a=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
        i=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
        self.call=ctypes.CDLL(str(flexible.resolve())).choose_blocks
        self.call.argtypes=[a,ctypes.c_int,i,i,a,ctypes.c_int,i,a,ctypes.c_int,i,a,ctypes.c_int,
                            a,ctypes.c_int,i,a]
        self.call.restype=ctypes.c_int

    def solve(self, graphs, rows, order, mixed):
        kinds=((0,0,0),*sorted({arc.kind for _,arcs in graphs for arc in arcs}))
        index={k:i for i,k in enumerate(kinds)}
        args=[]
        for n,arcs in graphs:
            degree=np.zeros(n+1,dtype=np.int32)
            incoming=np.zeros(n,dtype=np.int32)
            records=[]
            for arc in arcs:
                degree[arc.source+1]+=1
                incoming[arc.target]+=1
                records.append((arc.target,index[arc.kind],arc.due,incoming[arc.target]))
            assert max(incoming,default=0)<=31
            args.extend((degree.cumsum(dtype=np.int32),np.asarray(records,dtype=np.int64).reshape(-1,4),n))
        p=self.p
        gates=np.asarray([order.index(r) if r in order else len(order) for r in rows],dtype=np.int32)
        pref=np.asarray([(p.by[r].release,p.pref[r],p.by[r].first_due) for r in order],dtype=np.int64)
        route=np.zeros((len(order)+sum(n for n,_ in graphs),3),dtype=np.int32)
        stats=np.zeros(2,dtype=np.int64)
        used=self.call(pref,len(order),gates,*args,self.tariffs.table(kinds,mixed),len(kinds),route,stats)
        assert used>=-1
        result=dict(possible=used>=0,visited=int(stats[0]),vertices=[n for n,_ in graphs])
        if used<0:
            return result
        pos=[0]*3
        ready={r:[] for r in rows}
        events=[]
        t=issued=0
        for choice in route[:used][::-1].tolist():
            if choice[0]==-1:
                r=order[issued]
                t=max(t,p.by[r].release)+p.pref[r]
                assert t<=p.by[r].first_due
                events.append([t,"prefill",r])
                issued+=1
                continue
            group=[]
            charged=[]
            for j,edge in enumerate(choice):
                if edge:
                    assert issued>gates[j]
                    act=graphs[j][1][edge-1]
                    assert pos[j]==act.source
                    pos[j]=act.target
                    group.append(act.kind)
                    charged.append((rows[j],act))
            price=self.tariffs.price(tuple(group),mixed)
            assert price>=0
            t+=price
            assert all(t<=act.due for _,act in charged)
            events.append([t,"work",[[r,act.anchor,act.method,*act.kind,act.emitted] for r,act in charged]])
            for r,act in charged:
                ready[r].extend([t]*act.emitted)
        assert pos==[n-1 for n,_ in graphs] and issued==len(order) and t==int(stats[1])
        result.update(finish_ns=t,events=events,ready=ready)
        return result
