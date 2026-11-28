"""Interleave two paid programs with optional CDB and optional shared draft/target Core dispatch."""
from collections import Counter
import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import bellman_ford, NegativeCycleError

from elastic_source_program import compile_program, fee
from elastic_whole_audit import public_clock


NEVER = 1 << 58


@dataclass(frozen=True)
class Op:
    kind: int
    width: int
    heads: int
    body: int
    release: int
    latest: int
    output: tuple
    members: tuple

    def numbers(self):
        return self.kind,self.width,self.heads,self.body,self.release,self.latest


def deadline(output, seen, contract):
    due=NEVER
    for r in output:
        if r in contract:
            o=contract[r]
            due=min(due,o.first_due+seen[r]*o.gap)
        seen[r]+=1
    return due


def native_program(actions,panel,contract,quantum):
    ops=[]
    seen,loops=Counter(),Counter()
    for kind,_,_,group in actions:
        if kind=="prefill":
            r=group
            ops.append(Op(0,0,0,panel.pref[r],panel.by[r].release,deadline([r],seen,contract),(r,),(r,)))
            continue
        for _ in range(4//quantum):
            for r in group:
                loops[r]+=quantum
            output=tuple(r for r in group if loops[r]%panel.by[r].depth==0)
            width=len(group)
            ops.append(Op(1,width,len(output),quantum*panel.core[width],0,deadline(output,seen,contract),output,tuple(group)))
    return ops


def single_program(panel,o,words,source,contract,quantum):
    r=o.row
    seen=Counter()
    ops=[Op(0,0,0,panel.pref[r],o.release,deadline([r],seen,contract),(r,),(r,))]
    if source=="mask":
        assert quantum==1 and words==len(panel.refs[r]["words"])
        trace=compile_program(o,panel.refs[r],panel.tapes[r],None,"mask",panel.core,panel.head,panel.profiles,"2048_tail")
        for a in trace:
            draft=a.kind=="draft"
            body=fee(panel.profiles,[a.history],"2048_tail") if draft else panel.core[a.width]
            output=(r,)*a.emitted
            ops.append(Op(2 if draft else 1,a.width,a.heads,body,0,deadline(output,seen,contract),output,(r,)))
        return ops
    assert source in ("native","given2")
    while seen[r] < words:
        width=min(words-seen[r],2 if source=="given2" else 1)
        for k in range(quantum,o.depth+1,quantum):
            output=(r,)*width if k==o.depth else ()
            ops.append(Op(1,width,len(output),quantum*panel.core[width],0,deadline(output,seen,contract),output,(r,)))
    return ops


def pack(seq):
    return np.array([o.numbers() for o in seq],dtype=np.int64).reshape(-1,6)


class Aligner:
    def __init__(self,lib,panel):
        self.call=ctypes.CDLL(str(Path(lib).resolve())).align_native
        ptr64=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
        ptr8=np.ctypeslib.ndpointer(dtype=np.uint8,ndim=1,flags="C_CONTIGUOUS")
        self.call.argtypes=[ptr64,ctypes.c_int,ptr64,ctypes.c_int,ptr64,ptr64,ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr8]
        self.call.restype=ctypes.c_int
        self.core=np.asarray(panel.core,dtype=np.int64)
        self.head=np.asarray(panel.head,dtype=np.int64)

    def path(self,a,b,quantum,mode,discount=0):
        path=np.empty(len(a)+len(b),dtype=np.uint8)
        n=self.call(a,len(a),b,len(b),self.core,self.head,quantum,mode,discount,path)
        return path[:n].tolist() if n else None


def combine(a,b,path,panel,quantum,mode,discount=0):
    i=j=0
    timeline=[]
    for choice in path:
        x=a[i] if choice&1 else None
        y=b[j] if choice&2 else None
        i+=int(x is not None)
        j+=int(y is not None)
        refund=x.body*discount//10**6 if x and x.kind==1 else 0
        if x and y:
            assert mode>0 and x.kind and y.kind and x.width+y.width<=64
            if x.kind==y.kind==1:
                body=max(y.body,quantum*panel.core[x.width+y.width]-refund)
            else:
                assert mode==2 and quantum==1 and {x.kind,y.kind}=={1,2}
                body=max(x.body-refund,y.body)
            ns=body+panel.head[x.heads+y.heads]
            timeline.append((ns,max(x.release,y.release),x.output+y.output))
        else:
            op=x or y
            timeline.append((op.body-refund+panel.head[op.heads],op.release,op.output))
    assert (i,j)==(len(a),len(b))
    return timeline


def retime(timeline,contract,*,prefix_ends=(),sent_before=None,boundary=0):
    # Directed lower bounds X[v] >= X[u]+w. Reverse the sign for shortest paths.
    edges={}
    def at_least(u,v,w):
        edges[u,v]=min(edges.get((u,v),NEVER),-w)
    time_nodes=len(timeline)+1
    sent={}
    for i,(ns,release,output) in enumerate(timeline,1):
        at_least(i-1,i,ns)
        at_least(0,i,release+ns)
        if i<=len(prefix_ends):
            at_least(0,i,prefix_ends[i-1])
            at_least(i,0,-prefix_ends[i-1])
        elif i==len(prefix_ends)+1 and boundary:
            at_least(0,i,boundary+ns)
        for r in output:
            if r not in contract:
                continue
            o=contract[r]
            q=sent.setdefault(r,[])
            v=time_nodes
            time_nodes+=1
            at_least(i,v,0)
            if q:
                at_least(q[-1],v,0)
                at_least(v,q[-1],-o.gap)
            else:
                at_least(v,0,-o.first_due)
            q.append(v)
            if sent_before is not None:
                prior=sent_before.get(r,())
                if len(q)<=len(prior):
                    t=prior[len(q)-1]
                    at_least(0,v,t)
                    at_least(v,0,-t)
                else:
                    at_least(0,v,boundary)
            if len(q)>=32:
                at_least(q[-32],i,0)
    ix,iy=zip(*edges)
    graph=csr_matrix((list(edges.values()),(ix,iy)),shape=(time_nodes,time_nodes))
    try:
        distances=bellman_ford(graph,directed=True,indices=0)
    except NegativeCycleError:
        return None
    assert np.isfinite(distances).all()
    values=[-int(v) for v in distances]
    assert values[0]==0 and all(values[v]-values[u]>=-w for (u,v),w in edges.items())
    return values[1:len(timeline)+1]


def evaluate(timeline,clock,panel,contract,lengths):
    ready={r:[] for r in lengths}
    previous=0
    for (ns,release,output),end in zip(timeline,clock,strict=True):
        assert max(previous,release)+ns<=end
        previous=end
        for r in output:
            ready[r].append(end)
    clients={}
    for r,ts in ready.items():
        assert len(ts)==lengths[r]
        o=contract.get(r,panel.by[r])
        _,d=public_clock(o,ts)
        if r in contract and not d["passed"]:
            return None
        d["passed"]=d["first"]<=panel.by[r].first_due and d["max_gap"]<=panel.by[r].gap
        clients[r]=d
    return dict(clients=clients,drain_ns=clock[-1])


def pay(path,a,b,panel,quantum,mode,contract,lengths,discount=0):
    timeline=combine(a,b,path,panel,quantum,mode,discount)
    now=0
    clock=[]
    for ns,release,_ in timeline:
        now=max(now,release)+ns
        clock.append(now)
    out=evaluate(timeline,clock,panel,contract,lengths)
    if out is None:
        clock=retime(timeline,contract)
        if clock is None:
            return None
        out=evaluate(timeline,clock,panel,contract,lengths)
        assert out is not None
    starts={}
    i=j=0
    for mode_bit,(duration,_,_),end in zip(path,timeline,clock,strict=True):
        for used,seq,index in ((mode_bit&1,a,i),(mode_bit&2,b,j)):
            if used and seq[index].kind==0:
                row,=seq[index].members
                starts[row]=end-duration
        i+=bool(mode_bit&1)
        j+=bool(mode_bit&2)
    sizes={s["depth"]:s for s in panel.capacity["models"]["ouro"]}
    # A conservative bound reserves each admitted client's full public KV to drain.
    memory=sizes[4]["bf16_known_resident_weight_bytes"]+sum(
        (panel.by[r].prompt+panel.by[r].cap)*sizes[panel.by[r].depth]["full_kv_bytes_per_position"] for r in starts)
    assert len(starts)==len(lengths) and memory<=panel.capacity["memory_cap_bytes"]
    return out | dict(prefill_start=starts,all_reserved_bytes=memory),clock
