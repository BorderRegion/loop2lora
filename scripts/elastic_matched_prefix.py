"""Pay seven actual prefills and price the three decoder prefixes which violate the ordinary capacity cut."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_matched_evidence import min_blocks
from elastic_matched_prices import matched


INF=1<<56


def operations(p,r,source,width,record):
    o=p.by[r]
    j=record["critical_successors"]
    menu=record["candidates"]
    def blocks():
        if source=="free_copy":
            least,_=min_blocks(menu,j)
            for i in range(1,j+1):
                if least[i]>least[i-1]:
                    yield 1,0,i
            return
        i=0
        while i<j:
            if source=="native":
                w=got=1
            elif source=="given":
                w=got=min(width,j-i)
            elif source=="direct":
                w=min(1+len(menu[i]["proposal"]),j-i)
                got=min(1+menu[i]["matched"],w)
            else:
                raise ValueError(source)
            yield w,w,i+1
            i+=got
    ops=[]
    for w,heads,first in blocks():
        due=o.first_due+first*o.gap
        for level in range(1,o.depth+1):
            ops.append((w,heads if level==o.depth else 0,due if level==o.depth else INF,0))
    return np.array(ops,dtype=np.int64).reshape(-1,4)


def solve(path,p,order,rows,seq,mix_draft=False):
    arr=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    gates=np.asarray([order.index(r) if r in order else len(order) for r in rows],dtype=np.int32)
    assert all(r in order or not len(s) for r,s in zip(rows,seq,strict=True))
    pref=np.asarray([(p.by[r].release,p.pref[r],p.by[r].first_due) for r in order],dtype=np.int64)
    fn=ctypes.CDLL(str(path.resolve())).prefix_calendar
    fn.argtypes=[arr,ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.int32),arr,ctypes.c_int,arr,ctypes.c_int,
                 arr,ctypes.c_int,arr,arr,ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.uint8)]
    fn.restype=ctypes.c_int
    route=np.empty(sum(map(len,seq))+len(order),dtype=np.uint8)
    n=fn(pref,len(order),gates,seq[0],len(seq[0]),seq[1],len(seq[1]),seq[2],len(seq[2]),
         np.asarray(p.core,dtype=np.int64),np.asarray(p.head,dtype=np.int64),int(mix_draft),route)
    reverse=ctypes.CDLL(str(path.resolve())).latest_prefix
    reverse.argtypes=fn.argtypes[:-1]
    reverse.restype=ctypes.c_int64
    latest=reverse(pref,len(order),gates,seq[0],len(seq[0]),seq[1],len(seq[1]),seq[2],len(seq[2]),
                   np.asarray(p.core,dtype=np.int64),np.asarray(p.head,dtype=np.int64),int(mix_draft))
    assert (n>0 or not len(route))==(latest>=0)
    if not n:
        return dict(possible=not len(route),latest_start_ns=latest)
    # Independently price the chosen interleaving and enforce the actual prefill gate for each suffix.
    pos=[0,0,0]
    now=stage=0
    finishes=[]
    pref_times={}
    for mask in route[:n].tolist():
        if mask==8:
            r=order[stage]
            start=max(now,p.by[r].release)
            now=start+p.pref[r]
            assert now<=p.by[r].first_due
            stage+=1
            pref_times[r]=[start,now]
        else:
            active=[i for i in range(3) if mask&(1<<i)]
            assert all(stage>gates[i] for i in active)
            ops=[seq[i][pos[i]] for i in active]
            w=sum(int(o[0]) for o in ops)
            drafts=[int(o[3]) for o in ops if not o[0]]
            assert len(drafts)<=1 and (not (drafts and w) or mix_draft)
            now+=max(p.core[w],max(drafts,default=0))+p.head[sum(int(o[1]) for o in ops)]
            assert now<=min(int(o[2]) for o in ops)
            for i in active:
                pos[i]+=1
        finishes.append(now)
    assert stage==len(order) and pos==list(map(len,seq))
    return dict(possible=True,latest_start_ns=latest,actions=route[:n].tolist(),ends=finishes,prefills=pref_times)


def main(source,lib,output):
    _,p,_,_=matched()
    d=json.loads(source.read_bytes())
    order=d["order"]
    rows=sorted(map(int,d["pinned"]))
    cases={}
    for src,w in (("native",1),("free_copy",2),("free_copy",13),("direct",2),("direct",13),("given",2),("given",13)):
        records=d["copy"]["2" if w==1 else str(w)]["rows"]
        seq=[operations(p,r,src,w,records[str(r)]) for r in rows]
        cases[f"{src}/{w}"]=solve(lib,p,order,rows,seq)
    with output.open("x") as f:
        json.dump(dict(parent=digest(source),order=order,rows=rows,cases=cases,
                       scope="Other four clients have zero decode. All seven prefills retain their contiguous release, "
                             "price and deadline, and precede that client's target work. Free_copy pays one native "
                             "root per independently minimal number of blocks up to each prefix; all heads and other "
                             "positions are free. Paid fixed programs charge all target positions and heads. "
                             "A positive prefix is only a relaxation of complete seven-client service."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("source","lib","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.source,args.lib,args.output)
