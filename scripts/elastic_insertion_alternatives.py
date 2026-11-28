"""Reserve a separate trial budget for fully substituted whole-window native cohorts."""
import argparse
from copy import copy
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_insertion_clock import Panel,inputs
from elastic_insertion_cohorts import Groups
from elastic_insertion_reorder import prefill_orders,witness
from elastic_whole_inputs import event_writer


def trials(p,lengths,k,previous):
    unit={r:o.depth*p.core[1]+p.head[1] for r,o in p.by.items()}
    def work(r):
        o=p.by[r]
        return (p.pref[r]+(lengths[r]-1)*unit[r])*unit[r]//o.gap
    eligible=sorted((r for r,o in p.by.items() if o.release+p.pref[r]<=o.first_due),key=lambda r:(work(r),r))[:15]
    ids=sorted(set(eligible)|previous)
    events=sorted({v for r in ids for v in (p.by[r].release,p.by[r].first_due,p.by[r].first_due+2*p.by[r].gap)})
    a,b=np.array([(a,b) for a in events for b in events if a<b],dtype=np.int64).T
    load={}
    for r in ids:
        o=p.by[r]
        due=o.first_due
        prep=np.maximum(0,p.pref[r]-np.maximum(0,a-o.release)-np.maximum(0,due-b))
        # Heuristic ordering only. Every claimed success gets an executable native schedule.
        load[r]=prep/(b-a)
    by_hold=[]
    free=[]
    for g in combinations(ids,k):
        pressure=float(np.max(sum(load[r] for r in g)))
        if pressure>1.0000001:
            continue
        total=sum(work(r) for r in g)
        free.append((pressure,total,g))
        by_hold.append((-len(previous.intersection(g)),pressure,total,g))
    ranked=[sorted(by_hold),sorted(free),sorted(free,key=lambda x:(x[1],x[0],x[2]))]
    seen=set()
    for entries in zip(*ranked):
        for entry in entries:
            g=entry[-1]
            if g not in seen:
                seen.add(g)
                if next(prefill_orders(set(g),p.by,p.pref),None):
                    yield g


def main(lib,admit,output):
    shared=inputs()
    panels={}
    with event_writer(output.with_name("alternatives-actions.jsonl.gz")) as log:
        for name in ("q3/history","q3/fresh"):
            p=copy(Panel(name,shared))
            p.admitted=p.protected.copy()
            for world in ("public","native_complete"):
                lengths={r:(len(p.refs[r]["words"]) if world=="native_complete" and r in p.refs and p.refs[r]["complete"]
                            else o.cap) for r,o in p.by.items()}
                groups=Groups(p,lib,True)
                previous=set(p.protected)
                recap={}
                for k in (6,7,8):
                    tried=[]
                    sol=None
                    for g in trials(p,lengths,k,previous):
                        tried.append(g)
                        sizes={r:lengths[r] for r in g}
                        sol=witness(p,set(g),sizes,True)
                        if not sol and len(tried)<=36:
                            sol,_=groups.find(set(g),sizes)
                        if sol or len(tried)>=180:
                            break
                    if not sol:
                        recap[k]=dict(found=False,tested=len(tried))
                        break
                    report,acts=sol
                    recap[k]=dict(found=True,tested=len(tried),selected=g,**report)
                    log.write(json.dumps([name,world,k,g,acts],separators=(",",":"))+"\n")
                    previous=set(g)
                panels[name+"/"+world]=recap
    with output.open("x") as f:
        json.dump(dict(source=digest(admit),panels=panels,scope="Hindsight native admission over all 48 arrivals. "
                       "Public ranks every length at its cap. Native_complete may additionally use an actual "
                       "archived EOS. Unknowns are always charged to their full cap. Selection limits are heuristic."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("lib","admit","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.lib,args.admit,args.output)
