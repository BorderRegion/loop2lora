"""Find which initial response inputs pay for each seven-request opening, at fixed or first-round release."""
import argparse
from collections import Counter
import ctypes
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elastic_barrier_cohorts import audit_actions
from elastic_insertion_clock import inputs
from elastic_prefill_sources import correct, read, write
from elastic_whole_inputs import CAPACITY, full_window, outcome, prices


def initial(n, depth, core, head, mode):
    if not n:
        return (0,0,0),0
    assert n<depth
    if mode=="prompt":
        return (0,0,n),depth*core[n]+head[n]
    if mode=="head_joint":
        return (head[n+1]-head[1],0,n),depth*core[n]
    if mode=="head_after":
        return (0,head[n],n),depth*core[n]
    if mode=="after":
        return (0,depth*core[n]+head[n],n),0
    # Token j (one-based) starts after cycle j. Its residual j cycles
    # are completed in a descending-width wave. Charge every shallow head
    # even when its input later turns out to be correct.
    residual=sum(core[w]+head[1] for w in range(1,n+1))
    early_body=sum(core[min(t,n)] for t in range(1,depth))
    return (n*head[1],residual,n),early_body


class Fixed:
    def __init__(self,panel,refs,rows,lib):
        self.p=panel
        self.rows=tuple(rows)
        self.lengths={r:outcome(panel.by[r],refs,"cap") for r in rows}
        self.c=np.asarray(panel.core,dtype=np.int64)
        self.h=np.asarray(panel.head,dtype=np.int64)
        self.empty=np.empty(0,dtype=np.int64)
        buf=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
        self.solve=ctypes.CDLL(str(lib.resolve())).native_opening_cohort
        self.solve.argtypes=[buf,ctypes.c_int,buf,buf,buf,ctypes.c_int,ctypes.c_int,ctypes.c_int,buf]
        self.solve.restype=ctypes.c_int64
        self.orders=[]
        alternate=tuple(sorted(rows,key=lambda r:(panel.by[r].first_due-panel.pref[r],r)))
        for seq in dict.fromkeys((self.rows,alternate)):
            jobs=[]
            for r in seq:
                o=panel.by[r]
                jobs.append((r,o.release,o.first_due,o.gap,panel.pref[r],o.depth,self.lengths[r]))
            self.orders.append((seq,np.asarray(jobs,dtype=np.int64)))

    def check(self, openings, keep=False):
        for seq,jobs in self.orders:
            starts=np.asarray([openings[r] for r in seq],dtype=np.int64)
            for late in (0,1):
                end=self.solve(jobs,len(seq),starts,self.c,self.h,late,4,0,self.empty)
                if end<0:
                    continue
                if not keep:
                    return True
                cap=len(seq)+sum((self.lengths[r]-1)*self.p.by[r].depth//4 for r in seq)
                trace=np.zeros((cap,2),dtype=np.int64)
                assert self.solve(jobs,len(seq),starts,self.c,self.h,late,4,cap,trace)==end
                actions=[]
                visits=Counter()
                for mask,t in trace.tolist():
                    if not mask:
                        break
                    if mask<0:
                        r=seq[-mask-1]
                        before,after,n=openings[r]
                        actions.append(["opening",t-after-before-self.p.pref[r],t,[r,t-after,n]])
                    else:
                        rows=[r for i,r in enumerate(seq) if mask&(1<<i)]
                        for r in rows:
                            visits[r]+=4
                        heads=sum(visits[r]%self.p.by[r].depth==0 for r in rows)
                        actions.append(["core",t-4*self.p.core[len(rows)]-self.p.head[heads],t,rows])
                clocks=audit_actions(self.p,seq,self.lengths,actions,4,openings)
                assert all(v["passed"] for v in clocks["clients"].values())
                return dict(order=list(seq),late=late,actions=actions,clock=clocks)
        return None if keep else False


def main(lib,sources,whole,mode,output):
    refs,_,core,head,_,_,seen,_=inputs()
    base=read(whole)
    q=base["quarter"]
    rows=base["panels"]["perfect/prefill/3"]["order"]
    offers=full_window(q,1)
    p=SimpleNamespace(by={o.row:o for o in offers},pref=prices(offers,seen,"paid"),core=core,
                      head=head,capacity=read(CAPACITY))
    fixed=Fixed(p,refs,rows,lib)
    data=read(sources)["held"]
    known={}
    for r in rows:
        d=data[str(r)]
        gold=d["known_words"]
        if mode=="after":
            known[r]=1+max((correct(chain,gold[1:]) for chain in (
                d["lookup"].get("after_first",[]),d["lookup"]["arrival"][1:],
                d["upstream"].get("after_first",[]),d["upstream"]["arrival"][1:],
                d["majority_after_first"] or [],d["majority_arrival"][1:])),default=0)
        elif mode=="shallow":
            # These clients lack a native readout at the last prompt position.
            # Do not award evidence credit for any prompt-depth prediction.
            known[r]=0
        else:
            known[r]=max(correct(a,gold) for a in (d["lookup"]["arrival"],d["upstream"]["arrival"],d["majority_arrival"]))
        known[r]=min(known[r],3,fixed.lengths[r]-1)
    menus={r:[initial(n,p.by[r].depth,core,head,mode) for n in range(min(3,fixed.lengths[r]-1)+1)] for r in rows}
    histogram=Counter()
    minima={}
    best_score=None
    trials=0
    feasible=0
    for vector in product(*(range(len(menus[r])) for r in rows)):
        trials+=1
        openings={r:menus[r][n][0] for r,n in zip(rows,vector)}
        if not fixed.check(openings):
            continue
        feasible+=1
        missing=sum(max(0,n-known[r]) for n,r in zip(vector,rows))
        histogram[missing]+=1
        for i,r in enumerate(rows):
            minima[r]=min(minima.get(r,3),vector[i])
        score=(missing,sum(vector),max(vector),vector)
        if best_score is None or score<best_score:
            best_score=score
    witness=None
    if best_score is not None:
        vector=best_score[-1]
        openings={r:menus[r][n][0] for r,n in zip(rows,vector)}
        witness=fixed.check(openings,True)
        witness.update(vector=dict(zip(rows,vector)),missing=best_score[0],openings=openings,
                       separate_early_ns={r:menus[r][n][1] for r,n in zip(rows,vector)},
                       missing_words={r:data[str(r)]["known_words"][known[r]:n] for r,n in zip(rows,vector) if n>known[r]},
                       missing_unknown_ids=sum(max(0,n-max(known[r],len(data[str(r)]["known_words"]))) for r,n in zip(rows,vector)))
    write(output,dict(quarter=q,mode=mode,rows=rows,possible_vectors=feasible,tested=trials,
                      covered_initial_positions=known,by_missing_positions=histogram,
                      individually_minimum=minima,witness=witness))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library",type=Path)
    cli.add_argument("sources",type=Path)
    cli.add_argument("whole",type=Path)
    cli.add_argument("mode",choices=("prompt","shallow","after","head_joint","head_after"))
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    main(a.library,a.sources,a.whole,a.mode,a.output)
