"""Build real block schedules by adding each owner in different orders between the seven prefills."""
import argparse
from collections import Counter
from itertools import combinations
from math import prod
import json
from pathlib import Path

from elastic_barrier_work import ACCOUNTS, streams
from elastic_deadline_programs import evidence, read
from elastic_seven_interleave import Interleave


def main(lib, mode, output):
    panel, order, _, offers=evidence()
    data=read(ACCOUNTS)
    graphs=streams(panel,offers,data["guests"],mode)
    engine=Interleave(lib,panel,data["guests"],data["deadline_ns"])
    now=0
    seed=[]
    for r in order:
        now=max(now,panel.by[r].release)+panel.pref[r]
        assert now<=panel.by[r].first_due
        seed.append([now,"prefill",r])
    active=[((),{"events":seed,"finish_ns":now})]
    levels=[]
    best={}
    three={}
    for size in range(1,len(graphs)+1):
        next_level={}
        attempts=Counter()
        for owners,master in active:
            for r in sorted(set(graphs)-set(owners)):
                dummies=[i for i in order if i!=r][:2]
                answer=engine.interleave(master,[r,*dummies],[graphs[r],(1,[]),(1,[])],
                                         [mode,"ignore","ignore"],True)
                attempts["attempts"]+=1
                attempts["states"]+=answer["states"]
                if not answer["possible"]:
                    continue
                attempts["passed"]+=1
                sequence=owners+(r,)
                group=tuple(sorted(sequence))
                pool=next_level.setdefault(group,[])
                # Alternate insertion orders can create a different local
                # calendar even when they have the same makespan.
                if all(answer["events"]!=old[1]["events"] for old in pool):
                    pool.append((sequence,answer))
                    pool.sort(key=lambda pair:(pair[1]["finish_ns"],len(pair[1]["events"]),pair[0]))
                    del pool[2:]
        levels.append(dict(size=size,**attempts,distinct_groups=len(next_level)))
        if size==3:
            three=next_level
        active=[item for pool in next_level.values() for item in pool]
        if not active:
            break
        sequence,ans=min(active,key=lambda i:(i[1]["finish_ns"],i[0]))
        best=dict(insertion_order=sequence,events=ans["events"],finish_ns=ans["finish_ns"],
                  covered_work_owners=sorted(sequence))
    joint=[]
    if len(best["covered_work_owners"])<len(graphs):
        triples=sorted(combinations(sorted(graphs),3),key=lambda group:prod(graphs[r][0] for r in group))
        for group in triples:
            if prod(graphs[r][0] for r in group)>1_200_000:
                break
            others=tuple(sorted(set(graphs)-set(group)))
            for sequence,master in three.get(others,[]):
                result=engine.interleave(master,group,[graphs[r] for r in group],[mode]*3,True)
                joint.append(dict(fixed_insertion_order=sequence,flexible=group,possible=result["possible"],
                                  states=result["states"]))
                if result["possible"]:
                    best=dict(insertion_order=sequence,jointly_inserted=group,events=result["events"],
                              finish_ns=result["finish_ns"],covered_work_owners=sorted(graphs))
                    break
            if len(best["covered_work_owners"])==len(graphs):
                break
    with output.open("x") as f:
        json.dump(dict(mode=mode,levels=levels,joint_three=joint,witness=best,
                  scope="Seven real prefills. Fixed groupings of already inserted owners may move in time. "
                        "The last inserted owner explores its full legal block graph. Failed searches give no global exclusion."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("library",type=Path)
    p.add_argument("mode",choices=("all_free","unknown_free","paid_perfect","copy_only"))
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.library,args.mode,args.output)
