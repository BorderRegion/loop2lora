"""Charge the obligatory stages of every due prefix and sweep the original arrival clocks."""
import argparse
from fractions import Fraction
from functools import cache
from pathlib import Path

from elastic_arrival_envelope import MANIFEST
from elastic_history_pressure import BOUNDS, catalogue, cohorts, pair, read, write


@cache
def rates(model,stage,k):
    choices=[v for v in catalogue() if v["exact"] and v["model"]==model and v["stage"]==stage]
    winner=min(choices,key=lambda v:Fraction(v["ns"],min(k,v["width"])))
    return Fraction(winner["ns"],min(k,winner["width"])),winner


@cache
def necessary(model,short,long):
    n=short+long
    if not n:
        return Fraction(0)
    base_depth=16 if model=="huginn" else 4
    # Any subset of m due roots needs its own work. A dispatch cannot advance
    # one unstarted input twice. Select the m deepest for this inequality.
    body=max(base_depth*(m+min(m,long))*rates(model,"core",m)[0] for m in range(1,n+1))
    stages=("prelude","coda") if model=="huginn" else ("head",)
    return body+sum(n*rates(model,stage,n)[0] for stage in stages)


def frontier(model,jobs,deadlines,credit,metric):
    short_depth=16 if model=="huginn" else 4
    def gain(r):
        return {"history":r.history(credit),"reservation":(r.tokens+r.budget)*r.kv,"count":1}[metric]
    known=sorted((r for r in jobs if deadlines[r.row] is not None),key=lambda r:(deadlines[r.row],r.row))
    states={(0,0):(0,())}
    for r in known:
        dl=deadlines[r.row]
        for (s,l),(value,selected) in tuple(states.items()):
            key=(s+(r.depth==short_depth),l+(r.depth!=short_depth))
            if necessary(model,*key)<=dl and value+gain(r)>states.get(key,(-1,()))[0]:
                states[key]=(value+gain(r),selected+(r.row,))
    (short,long),(value,chosen)=max(states.items(),key=lambda p:p[1][0])
    unpriced=[r for r in jobs if deadlines[r.row] is None]
    return dict(value=value+sum(gain(r) for r in unpriced),ordered=chosen,free=[r.row for r in unpriced],
                priced_by_depth=[short,long],last_required_ns=pair(necessary(model,short,long)))


def main(output):
    metadata={r["row"]:r for r in read(MANIFEST)["requests"]}
    bounds={}
    arrivals={}
    for name,raw in cohorts().items():
        model=name.split("/")[0]
        jobs=[r for r in raw if r.budget>=2]
        tables={(v["depth"],v["upper"],v["slo"]):v for v in read(BOUNDS[model])["panels"][0]["deadline_table"]}
        out={}
        for credit in (0,1,3):
            deadlines={r.row:r.due(credit) for r in jobs}
            out[credit]={k:frontier(model,jobs,deadlines,credit,k) for k in ("history","count","reservation")}
            if name.split("/")[1].startswith("dev"):
                continue
            offsets={r.row:100*metadata[r.row]["arrival_100ns"] for r in jobs}
            origin=min(offsets.values())
            offsets={r:t-origin for r,t in offsets.items()}
            first={}
            for r in jobs:
                edge=next(v for v in (512,1024,2048,4096) if r.tokens<=v)
                cell=tables.get((r.depth,edge,metadata[r.row]["slo"]))
                first[r.row]=None if not cell or cell["ttft_ns"] is None else offsets[r.row]+cell["ttft_ns"]
            # Before the next arrival the roster only shrinks, and every
            # existing client's residual first-successor budget is nonincreasing.
            points=[]
            for now in sorted(set(offsets.values())):
                seen=[r for r in jobs if offsets[r.row]<=now]
                remaining={r.row:(None if first[r.row] is None or r.itl is None else
                                   min(now,first[r.row])+r.due(credit)-now) for r in seen}
                available=[r for r in seen if remaining[r.row] is None or remaining[r.row]>0]
                priced=[r for r in available if remaining[r.row] is not None]
                points.append(dict(at=now,eligible=[r.row for r in available],
                    history=frontier(model,available,remaining,credit,"history"),
                    priced_history=frontier(model,priced,remaining,credit,"history"),
                    count=frontier(model,available,remaining,credit,"count")))
            arrivals[f"{name}/{credit}"]=dict(points=points,
                maxima={k:max(range(len(points)),key=lambda i:points[i][k]["value"])
                        for k in ("history","priced_history","count")})
        bounds[name]=out
    write(output,dict(synchronous=bounds,first_successor_arrivals=arrivals))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
