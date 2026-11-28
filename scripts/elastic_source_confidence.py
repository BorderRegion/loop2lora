"""Sharp conservative width for monotone functions of the already-paid mask confidences."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from math import prod
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_role_audit import certificate
from elastic_role_clock import PPM, feasible
from elastic_source_information import GROUP, setup
from elastic_source_program import data
from elastic_source_tolerance import build


def conservative(traces,tapes,features,condition_width):
    kept={}
    totals=dict(packets_with_descendants=0,invalid_inputs=0,removed=0,collisions=0)
    examples=[]
    def vector(p,j):
        if features=="product":
            return (prod(p[:j]),)
        return tuple(p[:j]) if features=="prefix" else tuple(p)
    for r,trace in zip(GROUP,traces,strict=True):
        blocks=[a for a in trace if a.kind=="block" and a.emitted]
        positive=defaultdict(list)
        for a in blocks:
            p=tapes[r][a.index][1]
            for j in range(1,a.emitted):
                key=(a.width if condition_width else 0,j)
                positive[key].append((a.index,vector(p,j)))
        widths={}
        for a in blocks:
            p=tapes[r][a.index][1]
            width=1
            for j in range(1,a.width):
                v=vector(p,j)
                lower=next(((i,u) for i,u in positive[a.width if condition_width else 0,j]
                            if all(x<=y for x,y in zip(u,v,strict=True))),None)
                if lower is None:
                    break
                if j==a.emitted:
                    totals["collisions"]+=1
                    if len(examples)<4:
                        examples.append(dict(row=r,first_wrong_slot=j,rejected_at=a.index,positive_at=lower[0],
                                             positive_features=lower[1],rejected_features=v))
                width+=1
            assert a.emitted<=width<=a.width
            totals["packets_with_descendants"]+=int(a.width>1)
            totals["invalid_inputs"]+=a.width-a.emitted
            totals["removed"]+=a.width-width
            widths[a.index]=width
        kept[r]=widths
    return kept,totals,examples


def missing_inputs(record,os,end,pref,plans,refs,tapes,shallow,core,head,profiles,band,backend,kept,traces):
    errors=[]
    for r,trace in zip(GROUP,traces,strict=True):
        for a in trace:
            if a.kind!="block" or not a.emitted or kept[r][a.index]==a.emitted:
                continue
            i=a.index+a.emitted
            proposal=tapes[r][a.index][0][a.emitted-1]
            # The input to this first divergent output still has a native ancestor.
            assert i<len(refs[r]["words"]) and proposal!=refs[r]["words"][i]
            reads=shallow[r]["reads"][i-1]
            errors.append(dict(row=r,anchor=a.index,emitted=a.emitted,kept=kept[r][a.index],issued=a.width,
                               proposed_id=proposal,target_id=refs[r]["words"][i],
                               first_shallow_disagreement=next(d for d,w in enumerate(reads,1) if w!=proposal)))
    successful=[]
    tested=0
    for size in range(len(errors)+1):
        for selected in combinations(range(len(errors)),size):
            widths={r:m.copy() for r,m in kept.items()}
            for idx in selected:
                x=errors[idx]
                widths[x["row"]][x["anchor"]]=x["emitted"]
            net,_=build(record,os,end,pref,plans,core,head,profiles,band,backend,0,widths)
            ok,proof=feasible(net,PPM)
            certificate(net,PPM,0,"packets",clock=proof if ok else None,reject=None if ok else proof)
            tested+=1
            if ok:
                successful.append(list(selected))
        if successful:
            return dict(errors=errors,subsets_checked_through_first_success=tested,
                        minimum_extra_anchors=size,all_minimum_sets=successful)
    raise ValueError("restoring the full truncation must reproduce the known positive clock")


def main(output,source):
    refs,tapes,shallow,panels,core,head,profiles,_=data()
    _,offers,end,_,pref=panels[0]
    os=[o for o in offers if o.row in GROUP]
    report={}
    for band,arms in json.loads(source.read_bytes())["panels"].items():
        plans=setup(os,end,pref,refs,tapes,shallow,core,head,profiles,band)
        for backend in ("split","mix"):
            record=arms["same_choices_cut_at_start"][backend]
            if "actions" not in record:
                continue
            local=[plans(r,m.partition("/")[0]) for r,m in zip(GROUP,record["modes"],strict=True)]
            panel={}
            for features,by_width in (("product",False),("prefix",False),("prefix",True),("all",True)):
                widths,stats,examples=conservative(local,tapes,features,by_width)
                net,_=build(record,os,end,pref,plans,core,head,profiles,band,backend,0,widths)
                admitted,proof=feasible(net,PPM)
                certificate(net,PPM,0,"packets",clock=proof if admitted else None,reject=None if admitted else proof)
                panel[features+("/by_width" if by_width else "")]=dict(stats=stats,examples=examples,
                    widths=widths,total_refund_ns=sum(e.saving for e in net[1]),all_four=admitted,certificate=proof)
                if features=="all":
                    panel["minimum_extra_information"]=missing_inputs(record,os,end,pref,plans,refs,tapes,shallow,
                        core,head,profiles,band,backend,widths,local)
            report[band+"/"+backend]=panel
    with output.open("x") as f:
        json.dump(dict(source=digest(source),panels=report,scope="Optimistic in-sample monotone upper set. "
                       "Requires preserving each originally committed prefix and fixed roots/order. "
                       "Only a retained output's first j predecessor tokens must all stay in the verifier."),f,
                  separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("source",type=Path)
    args=p.parse_args()
    main(args.output,args.source)
