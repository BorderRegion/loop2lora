"""Find the minimum common incumbent Core refund that admits a fully paid additional native client."""
import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_align import Aligner, native_program, pack, pay, single_program
from elastic_insertion_clock import Panel, inputs
from elastic_whole_inputs import event_writer


def threshold(dp,aa,bb,mode,cap):
    path=dp.path(aa,bb,1,mode,cap)
    if path is None:
        return None
    lo,hi=-1,cap
    while hi-lo>1:
        mid=(hi+lo)//2
        alt=dp.path(aa,bb,1,mode,mid)
        if alt is None:
            lo=mid
        else:
            hi,path=mid,alt
    return hi,path


def main(lib,prefix,output):
    p=Panel("q3/history",inputs())
    dp=Aligner(lib,p)
    protected={r:p.by[r] for r in p.protected}
    original=native_program(p.rec["actions"],p,protected,1)
    left=pack(original)
    original_sizes={r:p.by[r].cap for r in p.admitted}
    panels={}
    with event_writer(output.with_name("discount-actions.jsonl.gz")) as log:
        for source,mode in (("native",1),("given2",1),("mask",1),("mask",2)):
            key=f"{source}/{mode}"
            upper=10**6
            rows={}
            for o in sorted(p.offers,key=lambda o:(o.row not in (16150,16145,16151),o.row)):
                r=o.row
                if r in p.admitted or (source=="mask" and r not in p.tapes):
                    continue
                n=len(p.refs[r]["words"]) if r in p.refs and p.refs[r]["complete"] else o.cap
                ctr=protected|{r:o}
                program=single_program(p,o,n,source,ctr,1)
                right=pack(program)
                # All actual same-drafter queries and the decisive examples get individual
                # thresholds. For every other row a lower bound above the current best is sufficient.
                ceiling=10**6 if source=="mask" or r in (16145,16150,16151) else upper
                ans=threshold(dp,left,right,mode,ceiling)
                if ans is None:
                    rows[r]={"excluded_at_ppm":ceiling,"words":n}
                    continue
                discount,path=ans
                upper=min(upper,discount)
                result=pay(path,original,program,p,1,mode,ctr,original_sizes|{r:n},discount)
                rows[r]=dict(first_absolute_ppm=discount,words=n,finite_buffer=result is not None)
                if result is not None:
                    stats,clock=result
                    rows[r]["calendar"]=stats
                    log.write(json.dumps([key,r,discount,path,clock],separators=(",",":"))+"\n")
            achieved=[v["first_absolute_ppm"] for v in rows.values() if "first_absolute_ppm" in v]
            panels[key]=dict(first_any_ppm=min(achieved,default=None),rows=rows)
    with output.open("x") as f:
        json.dump(dict(source=digest(prefix),panels=panels,scope="Q3 raw historical tariffs, original padded "
                       "incumbents including complete service to 16122. Preserve the other five contracts. "
                       "New client uses its actual completed length where known and full cap otherwise. A "
                       "discount is hypothetical, paid candidate body is a floor, and all heads/prefills are charged."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("lib","prefix","output"):
        cli.add_argument(arg,type=Path)
    args=cli.parse_args()
    main(args.lib,args.prefix,args.output)
