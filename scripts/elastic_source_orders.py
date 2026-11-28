"""Search the held-out capacity survivors for a complete timed dispatch with actual paid source choices."""

import argparse
from functools import cache
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_role_witness import client_witness, construct
from elastic_source_program import as_visits, data
from elastic_source_service import factory


def main(output,bound):
    refs,tapes,shallow,panels,core,head,profiles,_=data()
    bounds=json.loads(bound.read_bytes())["panels"]
    report={}
    for label,pop,end,_,pref in panels[:2]:
        offers={o.row:o for o in pop}
        for band in ("flat","2048_tail"):
            plans=factory(pop,refs,tapes,shallow,core,head,profiles,band)
            key=label+"/"+band
            panel=bounds[key]
            @cache
            def program(r,m):
                return as_visits(offers[r],plans(r,m),pref[r],end,core,head,profiles,band,for_search=True)
            routes=[]
            for backend in ("mix","split"):
                # Only the paid panel's fourth and the four in the comparable dev
                # panel can change the main question. The ordinary paid three already exist.
                if panel[backend]["upper"]<4:
                    continue
                for group in panel[backend]["largest_unexcluded"]:
                    modes=[panel["allowed"][str(r)]["programs"] for r in group]
                    best=tuple(min(ms,key=lambda m:program(r,m)[2][0]) for r,ms in zip(group,modes,strict=True))
                    trials=[best]
                    for name in ("slo_carry","feedback_carry","shallow_carry"):
                        if all(name in ms for ms in modes):
                            trials.append((name,)*len(group))
                    seen=set()
                    for config in dict.fromkeys(trials):
                        streams=[program(r,m) for r,m in zip(group,config,strict=True)]
                        shape=tuple(tuple((a.kind,a.width,a.out,a.head) for a in p[0]) for p in streams)
                        if shape in seen:
                            continue
                        seen.add(shape)
                        selected=[offers[r] for r in group]
                        actions,peak=construct(selected,streams,end,core,head,profiles["fastest"],
                                               "overlap" if backend=="mix" else "split",16,
                                               None if band=="flat" else profiles)
                        record=dict(rows=group,backend=backend,programs=config,furthest_level=peak,
                                    required_steps=sum(len(p[0]) for p in streams))
                        if actions:
                            clients=client_witness(actions,selected,streams,end)
                            record.update(actions=actions,clients=clients)
                        routes.append(record)
                        if actions and all(c["passed"] for c in clients):
                            break
            report[key]=routes
    with output.open("x") as f:
        json.dump(dict(bound_sha256=digest(bound),panels=report,
                       scope="Only a positive full client replay certifies attainability. "
                       "Ex-post cohort, local policy and dispatch order."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("bound",type=Path)
    args=p.parse_args()
    main(args.output,args.bound)
