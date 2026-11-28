"""Reprice and reorder the same seven native clients, charging each admitted stream to completion."""
import argparse
from collections import Counter
from copy import copy
from dataclasses import replace
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_align import Aligner, Op, deadline, native_program, pack, pay, single_program
from elastic_insertion_audit import Backward, check_path
from elastic_insertion_reorder import booked_order, prefill_orders, witness
from elastic_insertion_seventh import archives, six_panel
from elastic_matched_prices import LATE, PREVIOUS, matched
from elastic_whole_inputs import event_writer, outcome


def project(template, included, lengths, p, limits):
    done, visits=Counter(),Counter()
    out=[]
    for tag,members in template:
        rs=tuple(r for r in members if r in included and done[r]<lengths[r])
        if not rs:
            continue
        if tag=="prefill":
            r,=rs
            assert not done[r]
            out.append(Op(0,0,0,p.pref[r],p.by[r].release,deadline(rs,done,limits),rs,rs))
        else:
            for r in rs:
                visits[r]+=1
            emitted=tuple(r for r in rs if visits[r]%p.by[r].depth==0)
            out.append(Op(1,len(rs),len(emitted),p.core[len(rs)],0,deadline(emitted,done,limits),emitted,rs))
    assert all(done[r]==lengths[r] for r in included)
    return out


def ordinary_templates(p, others, sizes, limits):
    # Include ordinary reservations under the new prices, independent of the historic six schedules.
    clean=copy(p)
    clean.by=p.by|limits
    clean.admitted=clean.protected=set()
    clean.rec=dict(clients=[])
    solution=witness(clean,others,{r:sizes[r] for r in others},True)
    if solution:
        yield "fresh_reservation",native_program(solution[1],p,limits,1)
    seen=set()
    for order in prefill_orders(others,clean.by,p.pref):
        for late in (False,True):
            acts=booked_order(p,order,clean.by,{r:sizes[r] for r in others},late)
            if acts:
                signature=tuple((a[0],tuple(a[3]) if a[0]=="core" else a[3]) for a in acts)
                if signature not in seen:
                    seen.add(signature)
                    yield "fresh_order_"+str(len(seen)),native_program(acts,p,limits,1)


def main(source,lib,reverse,output):
    old,p,group,shared=matched()
    templates={}
    for label,cut,masks,ends in archives(PREVIOUS):
        six,_,_=six_panel(old,cut,masks,ends)
        templates[label]=[(b.kind,b.rows) for b in six.beats]
    fwd=Aligner(lib,p)
    back=Backward(reverse,p)
    by_case={}
    with event_writer(output.with_name("service-actions.jsonl.gz")) as events:
        for world in ("cap","earliest"):
            lengths={r:outcome(p.by[r],p.refs,world) for r in group}
            for keep in ("all","old_late_ceiling","paid_tail"):
                limits={r:p.by[r] for r in group if r!=LATE or keep=="all"}
                if keep=="old_late_ceiling":
                    prev=next(c for c in old.rec["clients"] if c["row"]==LATE)
                    limits[LATE]=replace(p.by[LATE],first_due=prev["first"],gap=prev["max_gap"])
                for movable in ((16110,LATE,16125,16134) if keep=="all" else (16110,LATE)):
                    others=group-{movable}
                    native={k:project(v,others,lengths,p,limits) for k,v in templates.items()}
                    native.update(ordinary_templates(p,others,lengths,limits))
                    options=[("native",1)]
                    if keep=="all":
                        options.append(("given2",1))
                    if movable in p.tapes:
                        options.extend([("mask",1),("mask",2)])
                    for src,mode in options:
                        key=f"{world}/{keep}/{movable}/{src}/{mode}"
                        child=single_program(p,p.by[movable],lengths[movable],src,limits,1)
                        target={}
                        for label,left in native.items():
                            seq=[left,child]
                            latest=back.latest(seq,mode)
                            path=fwd.path(pack(left),pack(child),1,mode)
                            assert (latest>=0)==(path is not None)
                            if path is None:
                                target[label]="excluded_with_absolute_deadlines"
                                continue
                            result=pay(path,left,child,p,1,mode,limits,lengths)
                            if result is None:
                                target[label]="absolute_only"
                                continue
                            rec,clock=result
                            audited=check_path(seq,path,clock,p,mode,0,limits,lengths,rec_with_string_keys(rec))
                            target[label]=dict(**rec,actual_passed=audited["passed"])
                            events.write(json.dumps([key,label,path,clock],separators=(",",":"))+"\n")
                        by_case[key]=target
    with output.open("x") as f:
        json.dump(dict(parent=digest(source),panels=by_case,
                       scope="All seven clients are fully priced, including the previously failed stream. "
                             "Old late ceilings or a late stream with no deadline are only lower controls. "
                             "Every exclusion here is for the local programs named, separate from the all-order cut."),f,separators=(",",":"))
        f.write("\n")


def rec_with_string_keys(rec):
    return rec|dict(clients={str(r):v for r,v in rec["clients"].items()})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("source","lib","reverse","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.source,args.lib,args.reverse,args.output)
