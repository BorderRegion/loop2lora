"""How much native KV can simultaneously belong to deadline-eligible first visits?"""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
from statistics import median

from elastic_arrival_envelope import MANIFEST, records


ROOT=Path("evidence/207")
CAP=ROOT/"cohort-capacity.json"
BOUNDS={"huginn":ROOT/"huginn-recovered-prefill-bound.json","ouro":ROOT/"ouro-prefill-deadline-bound.json"}
CURVES=sorted({p for pattern in ("*-curves.jsonl","*-l2048.jsonl","*-natural-widths.jsonl",
                                 "ouro4-intermediate-widths.jsonl","ouro4-nine-longer.jsonl") for p in ROOT.glob(pattern)})


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_bytes())


def pair(x):
    return [x.numerator,x.denominator]


@dataclass(frozen=True)
class Request:
    row:int
    depth:int
    tokens:int
    budget:int
    itl:int|None
    kv:int

    def credit(self,available):
        return min(available,self.budget-2)

    def due(self,credit):
        return None if self.itl is None else (self.credit(credit)+1)*self.itl

    def history(self,credit):
        return (self.tokens+self.credit(credit))*self.kv


def cohorts():
    capacity=read(CAP)
    rows=read(MANIFEST)["requests"]
    panels={}
    for name,path in BOUNDS.items():
        table={(v["depth"],v["upper"],v["slo"]):v["itl_ns"] for v in read(path)["panels"][0]["deadline_table"]}
        sizes={v["depth"]:v["full_kv_bytes_per_position"] for v in capacity["models"][name]}
        def make(row):
            n=row["models"][name]["tokens"]
            d=row[name+"_depth"]
            edge=next(e for e in (512,1024,2048,4096) if n<=e)
            return Request(row["row"],d,n,row["output_budget"],table.get((d,edge,row["slo"])),sizes[d])
        by={r["row"]:make(r) for r in rows}
        for c in capacity["cohorts"]["panels"]:
            if c["model"]==name and c["concurrency"]==32:
                panels[f"{name}/dev{c['depth']}"]=[by[r] for r in c["rows"]]
        for q in (2,3):
            panels[f"{name}/q{q}"]=[by[r["row"]] for r in rows if r["quarter"]==q]
    return panels


@cache
def catalogue():
    rows=[]
    for path in CURVES:
        raw=records(path)
        model=raw[0]["model"]
        for line,v in enumerate(raw,1):
            if v["kind"]!="price" or v["positions_per_kv"]!=1:
                continue
            n=min(v["logical_w"],v["kv_rows"])
            for mode,samples in v["event_host_ms"].items():
                if not samples:
                    continue
                ns=int(median(t[1] for t in samples)*10**6)
                assert ns>0
                equal=v[mode+"_output_diff"]==0 and v[mode+"_kv_diff"]==0
                rows.append(dict(model=model,depth=raw[0]["depth"],stage=v["stage"],width=n,
                                 ns=ns,exact=equal,length=v["length"],file=str(path),line=line,mode=mode))
    return rows


def unit(model,width,arm,capacity):
    if arm=="peak":
        v=capacity["models"][model][0]
        return Fraction(v["core_only_flop_floor_per_position"],v["depth"]*100_000),None
    offers=[v for v in catalogue() if v["model"]==model and v["stage"]=="core" and (v["exact"] or arm=="fast")]
    def rate(v):
        return Fraction(v["ns"],min(width,v["width"]))
    winner=min(offers,key=rate)
    return rate(winner),winner


def best_subset(rows,credit,rate,metric):
    # All jobs released together. Under the fractional Core price a subset is
    # feasible iff each earliest-deadline prefix fits. Store the best value for
    # each exact number of paid visits. Unknown contracts get free work.
    states={0:(0,())}
    for r in sorted(rows,key=lambda x:(x.itl is None,x.due(credit) or 0,x.row)):
        deadline=r.due(credit)
        visits=0 if deadline is None else r.depth
        gain={"history":r.history(credit),"reservation":(r.tokens+r.budget)*r.kv,"count":1}[metric]
        for before,(value,chosen) in tuple(states.items()):
            work=before+visits
            if deadline is not None and work*rate>deadline:
                continue
            if value+gain>states.get(work,(-1,()))[0]:
                states[work]=(value+gain,chosen+(r.row,))
    work,(value,chosen)=max(states.items(),key=lambda p:(p[1][0],-p[0]))
    return dict(value=value,visits=work,order=chosen)


def main(output):
    cap=read(CAP)
    data={}
    for name,rows in cohorts().items():
        model=name.split("/")[0]
        active=[r for r in rows if r.budget>=2]
        configs=cap["models"][model]
        weight=configs[0]["bf16_known_resident_weight_bytes"]
        results={}
        for arm in ("native","fast","peak"):
            variants={"all":active}
            if any(r.itl is None for r in active):
                variants["priced_only"]=[r for r in active if r.itl is not None]
            bounds={}
            for variant,jobs in variants.items():
                for credit in (0,1,3):
                    width=len(jobs)
                    steps=[]
                    while True:
                        rate,witness=unit(model,width,arm,cap)
                        count=best_subset(jobs,credit,rate,"count")
                        steps.append([width,pair(rate),count["value"]])
                        if count["value"]==width:
                            break
                        assert 0<count["value"]<width
                        width=count["value"]
                    bounds[f"{variant}/{credit}"]=dict(count=count,history=best_subset(jobs,credit,rate,"history"),
                        reservation=best_subset(jobs,credit,rate,"reservation"),steps=steps,price_row=witness)
            results[arm]=dict(bounds=bounds)
        data[name]=dict(active=[r.__dict__ for r in active],no_successor_budget=[r.row for r in rows if r.budget<2],
                        weight_floor=weight,raw_prompt_kv=sum(r.history(0) for r in active),
                        unpriced=[r.row for r in active if r.itl is None],arms=results)
    write(output,dict(memory_cap=cap["memory_cap_bytes"],cohorts=data))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
