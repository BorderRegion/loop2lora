"""Price partial Core overlap, then bill unavoidable target rows of the other four requests."""
import argparse
from copy import copy
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_deadline_graph import FlexibleCalendars, graph
from elastic_deadline_programs import BASE, DRIVERS, Calendars, INF, evidence
from elastic_insertion_order_bounds import prefill_windows
from elastic_source_program import fee
from elastic_whole_inputs import outcome


class Prices(Calendars):
    def __init__(self,p,overlap,head_mode,credit=0):
        self.p=p
        self.overlap=overlap  # Percent of the shorter of the two Core bodies.
        self.head_mode=head_mode
        self.credit=credit

    @lru_cache(maxsize=8192)
    def price(self, group, mixed):
        widths,heads,bands=zip(*group)
        w,h=sum(widths),sum(heads)
        history=[b for b in bands if b]
        slots=13*len(history)
        if slots+w>64 or h>64 or (w and slots and not mixed):
            return -1
        draft=fee(self.p.profiles,history,"2048_tail") if slots else 0
        if self.head_mode=="separated":
            read=self.p.head[slots]+self.p.head[h-slots]
        else:
            read=0 if self.head_mode=="free" else self.p.head[h]
        def reduced(u):
            target=self.p.core[w+u]
            return target+draft-min(target,draft)*self.overlap//100+read-u*self.credit
        return min(reduced(u) for u in range(65-slots-w)) if self.credit else reduced(0)


def clocks_with_credit(p,order,end,price_per_cell):
    # X(t) is the number of required guest target cells produced by t (prorated within a tick).
    # Every tick costs at least lambda times the number of those cells, so t-lambda*X(t) is monotone.
    others=set(order)-set(DRIVERS)
    early,late=prefill_windows(order,p.by,p.pref)
    caps={r:outcome(p.by[r],p.refs,"earliest") for r in others}
    def due_cells(t):
        return {r:p.by[r].depth*max(0,min(caps[r]-1,(t-p.by[r].first_due)//p.by[r].gap)) for r in others}
    total=due_cells(end)
    first=min(o.release for r,o in p.by.items() if r in order)
    def shifted_release(t):
        can_start=sum(total[r] for r in others if early[r][1]<t)
        forced=sum(min(max(0,min(t,b)-a) for a,b in (early[r],late[r])) for r in order)
        max_discount=min(can_start*price_per_cell,max(0,t-first-forced))
        return t-max_discount
    def shifted_due(t):
        t=min(t,end)
        return t-price_per_cell*sum(due_cells(t).values())
    virtual=copy(p)
    virtual.by=p.by.copy()
    for r in order:
        virtual.by[r]=replace(p.by[r],release=shifted_release(p.by[r].release),
                              first_due=shifted_due(p.by[r].first_due))
    return virtual,shifted_due,total


def main(flexible,fixed,out):
    p,order,_,offers=evidence()
    horizons=[offers[r]["horizon"] for r in DRIVERS]
    graphs=[graph(p.by[r],offers[r],n) for r,n in zip(DRIVERS,horizons,strict=True)]
    end=max(p.by[r].first_due+n*p.by[r].gap for r,n in zip(DRIVERS,horizons,strict=True))
    optimizer=FlexibleCalendars(p,flexible,fixed)
    def probe(percent,head_mode):
        optimizer.tariffs=Prices(p,percent,head_mode)
        return optimizer.solve(graphs,DRIVERS,order,True)
    thresholds={}
    for mode in ("pooled","separated","free"):
        both={0:probe(0,mode),100:probe(100,mode)}
        if not both[100]["possible"] or both[0]["possible"]:
            best=0 if both[0]["possible"] else None
        else:
            lo,hi=0,100
            while hi-lo>1:
                mid=(lo+hi)//2
                both[mid]=probe(mid,mode)
                if both[mid]["possible"]: hi=mid
                else: lo=mid
            best=hi
        thresholds[mode]=dict(minimum_percent=best,possible={k:v["possible"] for k,v in sorted(both.items())},
                              first_witness=both[best] if best is not None else None)

    highest=min(p.core[w]//w for w in range(1,len(p.core)))
    trials={}
    for lam in (highest,highest//2,highest//4):
        virtual,deadline,total=clocks_with_credit(p,order,end,lam)
        reduced=[(size,[replace(edge,due=deadline(edge.due)) for edge in arcs]) for size,arcs in graphs]
        optimizer=FlexibleCalendars(virtual,flexible,fixed)
        optimizer.tariffs=Prices(p,100,"pooled",lam)
        ans=optimizer.solve(reduced,DRIVERS,order,True)
        trials[lam]=dict(possible=ans["possible"],visited=ans["visited"],positions=total,deadline_ns=end,
                        reduced_deadline_ns=deadline(end),releases={r:virtual.by[r].release for r in order},
                        first_deadlines={r:virtual.by[r].first_due for r in order},
                        best_virtual_finish_ns=ans.get("finish_ns"))
        if not ans["possible"]: break
    with out.open("x") as f:
        json.dump(dict(source=digest(Path("evidence/226/frontier.json")),native_cut=digest(BASE/"prices.json"),
                       overlap=thresholds,credit=trials,deadline_ns=end,scope="The four other streams have free "
                       "correct predecessors, free heads and no ordering in the credit bound. Nonzero overlap is "
                       "a tariff parameter, not an observed mixed kernel."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("flexible","fixed","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.flexible,args.fixed,args.output)
