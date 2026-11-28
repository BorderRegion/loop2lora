"""Count outstanding guest target positions that can fit around a fixed three-stream witness."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_deadline_programs import DRIVERS, INF, evidence, read
from elastic_source_program import fee
from elastic_whole_inputs import outcome


def capacity(p,order,record,end,widths,percent):
    others=sorted(set(order)-set(DRIVERS))
    needed={r:p.by[r].depth*max(0,min(outcome(p.by[r],p.refs,"earliest")-1,
                      (end-p.by[r].first_due)//p.by[r].gap)) for r in others}
    limit=sum(needed.values())
    available=0
    width=0
    able=set()
    time=np.full(limit+1,INF,dtype=np.int64)
    time[0]=0
    # time[c] stores the earliest real wall time having paid c guest loop-position visits.
    def plain(t):
        for c in range(available):
            if t[c]>end: continue
            n=min(width,available-c)
            if n:
                view=t[c+1:c+1+n]
                np.minimum(view,t[c]+core[1:n+1],out=view)
    core=np.asarray(p.core,dtype=np.int64)
    for _,kind,detail in record["events"]:
        plain(time)
        if kind=="prefill":
            r=detail
            time=np.maximum(time,p.by[r].release)+p.pref[r]
            time[time>p.by[r].first_due]=INF
            if r in needed:
                able.add(r)
                available+=needed[r]
                width=sum(min(widths[g],needed[g]//p.by[g].depth) for g in able)
            continue
        w=sum(op[3] for op in detail)
        h=sum(op[4] for op in detail)
        lengths=[p.by[r].prompt+index for r,index,_,_,_,band,_ in detail if band]
        draft=fee(p.profiles,lengths,"2048_tail") if lengths else 0
        due=min((p.by[r].first_due+(a+1)*p.by[r].gap for r,a,_,_,_,_,n in detail if n),default=end)
        after=np.full_like(time,INF)
        for added in range(min(width,64-w-13*len(lengths),available)+1):
            body=p.core[w+added]
            price=body+draft-min(body,draft)*percent//100+p.head[h]
            view=after[added:available+1]
            np.minimum(view,time[:len(view)]+price,out=view)
        after[after>min(end,due)]=INF
        time=after
    plain(time)
    indices=np.flatnonzero(time<=end)
    assert len(indices) and len(indices)==int(indices[-1])+1
    maximum=int(indices[-1])
    return dict(requested=needed,extra_widths=widths,allowed_positions=maximum,
                missing=limit-maximum,earliest_at_maximum_ns=int(time[maximum]))


def main(output):
    p,order,_,_=evidence()
    directory=Path("evidence/226")
    frontier=read(directory/"frontier.json")
    detached=read(directory/"readouts.json")
    physical=read(directory/"physics.json")
    witnesses={"terminal_ideal":(frontier["arms"]["mix"]["full"],100),
               "detached_ideal":(detached["ideal"],100),
               "terminal_boundary":(physical["overlap"]["pooled"]["first_witness"],physical["overlap"]["pooled"]["minimum_percent"]),
               "detached_boundary":(detached["boundary"],detached["minimum_integer_percent"])}
    outcomes={}
    for name,(clock,percentage) in witnesses.items():
        data={}
        for a,b in product((1,2,4,8,13),repeat=2):
            widths={16110:a,16114:b,16145:1,16153:1}
            data[f"{a}/{b}"]=capacity(p,order,clock,physical["deadline_ns"],widths,percentage)
        outcomes[name]=data
    with output.open("x") as f:
        json.dump(dict(sources={k:digest(directory/(k+".json")) for k in ("frontier","physics","readouts")},
                       cases=outcomes,scope="The local dispatch groups and their order are fixed. All wall times "
                       "may move. Extra positions only require an admitted guest and the total outstanding quota. "
                       "Their proposals, heads, relative order and intermediate deadlines are free. A deficit is "
                       "an exclusion for this order; success is only a relaxation of native service."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
