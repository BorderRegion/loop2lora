"""Try the same successful clients and their union under an ordinary, separated-role calendar."""
import argparse
from functools import cache
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_role_witness import client_witness, construct
from elastic_source_information import oracle
from elastic_source_program import as_visits, compile_program
from elastic_whole_inputs import data, full_window, prices


def main(folder,output):
    src=folder/"blocks.json"
    controls=json.loads(src.read_bytes())["online"]["q2/x20/known/paid"]
    refs,tapes,core,head,profiles,obs,_=data()
    fs=full_window(2,20)
    by={o.row:o for o in fs}
    pref=prices(fs,obs,"paid")
    mixed=set(controls["mask/mix"]["passed"])
    ordinary=set(controls["native/split"]["passed"])
    first,last=14119,14131
    outside=sorted(r for r in mixed if not first<=r<=last)
    assert {r for r in ordinary if not first<=r<=last}==set(outside)
    before=[r for r in outside if r<first]
    after=[r for r in outside if r>last]
    horizon=by[after[0]].release
    def serial(ids,t):
        clocks=[]
        for r in ids:
            o=by[r]
            start=max(o.release,t)
            first_token=start+pref[r]
            n=len(refs[r]["words"])
            unit=o.depth*core[1]+head[1]
            t=first_token+(n-1)*unit
            assert first_token<=o.first_due and unit<=o.gap
            clocks.append([r,start,first_token,t,n])
        return clocks
    left=serial(before,0)
    right=serial(after,horizon)
    assert left[-1][3]<=by[first].release
    cases={"mixed_clients":sorted(mixed-set(outside))}
    additions=sorted(ordinary-mixed)
    for k in range(1,len(additions)+1):
        cases[f"union_{k}"]=sorted(set(cases["mixed_clients"])|set(additions[:k]))
    union=cases[f"union_{len(additions)}"]
    eligible=[r for r in tapes if first<=r<=last and r not in union and by[r].release+pref[r]<=by[r].first_due]
    cheapest=min(eligible,key=lambda r:(pref[r]+(len(refs[r]["words"])-1)*(by[r].depth*core[1]+head[1]),r))
    cases["union_plus_shortest"]=sorted([*union,cheapest])
    @cache
    def program(r,m):
        o=by[r]
        tr=(oracle(o,refs[r],tapes[r],pref[r],horizon,core,head,profiles,"2048_tail",m)
            if m=="oracle_full" else compile_program(o,refs[r],tapes[r],None,m,core,head,profiles,"2048_tail"))
        return as_visits(o,tr,pref[r],horizon,core,head,profiles,"2048_tail",for_search=True)
    pool=sorted(set(union)|set(eligible))
    # Seek a 14-client ordinary witness first, then a 13-client witness. Rank by
    # the entire paid private program, including context length and the prefill.
    for size in (7,6):
        by_work=sorted(combinations(pool,size),key=lambda g:sum(program(r,"oracle_full")[2][0] for r in g))
        for j,g in enumerate(by_work[:8]):
            if list(g) not in cases.values():
                cases[f"cost_{size}_{j}"]=list(g)
    reports={}
    attained=set()
    for label,group in cases.items():
        if label.startswith("cost_") and len(group) in attained:
            continue
        os=[by[r] for r in group]
        modes=("mask_pause","oracle_full") if label=="mixed_clients" else ("oracle_full",)
        trials=[]
        for m in modes:
            prs=[program(r,m) for r in group]
            acts,furthest=construct(os,prs,horizon,core,head,profiles["fastest"],"split",5,profiles)
            rec=dict(local=m,furthest_layer=furthest,required=sum(len(p[0]) for p in prs))
            if acts:
                clients=client_witness(acts,os,prs,horizon)
                assert all(c["passed"] for c in clients)
                rec.update(actions=acts,clients=clients,full_window_passed=sorted([*outside,*group]))
                attained.add(len(group))
            trials.append(rec)
            if acts:
                break
        reports[label]=dict(group=group,trials=trials)
    with output.open("x") as f:
        json.dump(dict(source=digest(src),before=left,after=right,central_end=horizon,cases=reports,
                       scope="Ex-post cohort and order on the original 48-arrival calendar. Nonparticipants may be "
                             "refused at arrival. Ordinary split pays every true operation. Only a checked full "
                             "schedule establishes attainability; failed searches have no exclusion force."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.folder,args.output)
