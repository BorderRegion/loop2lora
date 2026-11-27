"""Price actual single-stream draft programs while relaxing all cross-request dispatch choices."""

import argparse
from itertools import accumulate
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_arrival_schedule import costs,prefill_prices
from elastic_entry_intervals import problem,solve
from elastic_entry_sources import load
from elastic_entry_wave import choose,qualify,replay


SOURCES=("none","copy","table","copy_table","paid_table","qualified","blind")


def programs(o,end,refs,events,pref,core,head):
    words=refs[o.row]["words"]
    n=len(words)-1
    paths={}
    for src in SOURCES:
        settings=[(0,"wait")]+[(probe,mode) for probe in sorted({1,2,3,o.depth-1})
                                for mode in ("wait","replace")]
        if src in ("qualified","blind"):
            settings=[(0,"wait")]
        for probe,mode in settings:
            trial=replay([o],end,refs,events,pref,core,head,src,"static","all",probe,mode,log=True)
            cols=[[0]*n for _ in range(3)]
            at=0
            for act in trial["actions"]:
                if act["kind"]=="core":
                    assert act["roots"]==[o.row] and 0<=at<n
                    cols[0][at]+=1+len(act["children"])
                    cols[1][at]+=1
                    cols[2][at]+=len(act["probes"])+len(act["terminals"])+len(act["child_heads"])
                    if act["emitted"]:
                        at=act["emitted"][0][1]-1
            assert at==n and sum(cols[0])==n*o.depth+trial["counts"].get("discarded_cells",0)
            paths[(src,probe,mode)]=tuple(tuple(accumulate(col,initial=0)) for col in cols)
    return paths


def attach(p,paths,head,ideal,refs):
    head_floor=min(head[w]//w for w in range(1,len(head)))
    for part in p["parts"]:
        rid,lo,hi=part["row"],part["lo"],part["hi"]
        alt={(v[0][hi]-v[0][lo],v[1][hi]-v[1][lo],(v[2][hi]-v[2][lo])*head_floor)
             for v in paths[rid].values()}
        if ideal:
            # In the constructive E217 perfect-entry witness, pairs start at even roots.
            n=len(refs[rid]["words"])-1
            work=ticks=heads=0
            for i in range(lo,hi):
                if i%2==0:
                    k=min(n-i,2)
                    work+=k*refs[rid]["depth"]
                    ticks+=refs[rid]["depth"]
                    heads+=k
            alt.add((work,ticks,heads*head_floor))
        if part["whole"]:
            alt={(w,h,0) for w,h,_ in alt}
        else:
            # Each read belongs to the actual tick of the current verified root. Equal
            # chunk numbering as in problem(). Distinct head chunks are charged once.
            serial_id=next(j for j,item in enumerate(p["serial"])
                           if item["row"]==rid and item.get("lo")==lo)
            p["serial"][serial_id]["time"]=0
            part["head_fund"]=serial_id
        # Remove coordinate-wise dominated choices only. Each remaining lower-cost choice
        # may be selected independently by the oracle in each range and whole-lane term.
        part["recipes"]=[v for v in sorted(alt)
                         if not any(other!=v and all(a<=b for a,b in zip(other,v,strict=True)) for other in alt)]


def main(args):
    data=json.loads(args.bounds.read_bytes())
    events={int(k):v for k,v in data["events"].items()}
    ref,tokens,_=load()
    qualify(events,ref,tokens)
    offers,end,est,core,head=costs()
    for row in events.values():
        for e in row:
            e["program_source"]=any(choose(e,src)==e["actual"] for src in SOURCES)
    paths={o.row:programs(o,end,ref,events,prefill_prices("dev",est),core,head)
           for o in offers if ref[o.row]["complete"]}
    records=[]
    for label in ("dev","paid_guest"):
        base=data["panels"][label]["unlimited_dictionary"]["groups"]
        groups=[(g["rows"],False,False) for g in base]
        groups.append(([14119,14123,14124] if label=="dev" else [14119,14122,14124],False,True))
        if label=="dev":
            groups.append(([14119,14123,14124,14127,14130],True,True))
        pref=prefill_prices(label,est)
        for ids,ideal,control in groups:
            cohort=[o for o in offers if o.row in ids]
            for stride in (512,64,24,12):
                p=problem(cohort,end,events,"given" if ideal else "program_source",pref,core,head,stride)
                seen={}
                for item in p["serial"]:
                    if item["kind"]=="minimum_head_time":
                        item["lo"]=seen.get(item["row"],0)
                        seen[item["row"]]=item["lo"]+stride
                attach(p,paths,head,ideal,ref)
                proof=solve(p,core)
                if control and proof:
                    raise ValueError("separated a known constructive dispatch")
                if proof or stride==12:
                    records.append(dict(label=label,rows=ids,ideal=ideal,control=control,
                                        stride=stride,certificate=proof,problem=p if proof else None))
                    print(label,ids,"perfect" if ideal else "actual",stride,bool(proof),flush=True)
                    break
    totals={rid:[dict(source=key[0],probe=key[1],on_conflict=key[2],cells=v[0][-1],ticks=v[1][-1],
                      reads=v[2][-1]) for key,v in opts.items()] for rid,opts in paths.items()}
    args.output.write_text(json.dumps(dict(sources={str(args.bounds):digest(args.bounds)},groups=records,
                                          programs=totals,scope="Static local action sequences may be chosen "
                                          "separately per request; arbitrary global dispatch, optimistic "
                                          "independent program choice for each weighted range. Withholding "
                                          "only a shadow while advancing the same root can change its local program."),
                                     separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bounds",type=Path)
    p.add_argument("output",type=Path)
    main(p.parse_args())
