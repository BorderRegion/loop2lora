"""Find the first joint deadline admitting no purchased/copy block schedule, or return a witness."""
import argparse
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_deadline_graph import FlexibleCalendars, graph
from elastic_deadline_programs import BASE, DRIVERS, RAW, evidence, read


def main(flexible, fixed, output):
    p,order,old,offers=evidence()
    solve=FlexibleCalendars(p,flexible,fixed)
    limits=tuple(offers[r]["horizon"] for r in DRIVERS)
    times=sorted({p.by[r].first_due for r in order} | {
        p.by[r].first_due+i*p.by[r].gap for r,n in zip(DRIVERS,limits,strict=True) for i in range(1,n+1)})
    assert all(x<=y for fee in [p.core,p.head,*p.profiles.values()] for x,y in zip(fee,fee[1:]))

    def inputs(t):
        need=tuple(max(0,min(n,(t-p.by[r].first_due)//p.by[r].gap)) for r,n in zip(DRIVERS,limits,strict=True))
        chosen={r for r in order if p.by[r].first_due<=t} | {r for r,n in zip(DRIVERS,need,strict=True) if n}
        count=1+max((order.index(r) for r in chosen),default=-1)
        return need,count

    @lru_cache(maxsize=256)
    def test(need, count, mixed, discount=()):
        programs=[]
        for r,n in zip(DRIVERS,need,strict=True):
            offer=offers[r]
            if r in discount:
                offer=offer|dict(copy=list(map(max,offer["mask"],offer["copy"])))
            programs.append(graph(p.by[r],offer,n))
        return solve.solve(programs,DRIVERS,order[:count],mixed)

    first_need,first_count=inputs(old["first_impossible_event_ns"])
    known=read(Path("evidence/226/measure.json"))
    early={}
    for mode,mixed in (("split",False),("mix",True)):
        early[mode]=test(first_need,first_count,mixed)
        assert early[mode]["finish_ns"]==known["early"]["all_correct"]["modes"][mode]["best"]["clock"]["finish_ns"]
    pairs={}
    for pair in combinations(DRIVERS,2):
        need=tuple(n if r in pair else 0 for r,n in zip(DRIVERS,limits,strict=True))
        pairs[",".join(map(str,pair))]={s:test(need,len(order),m) for s,m in (("split",False),("mix",True))}
    end_need,end_count=inputs(times[-1])
    assert end_need==limits and end_count==len(order)
    outcome={}
    for mode,mixed in (("split",False),("mix",True)):
        full=test(limits,end_count,mixed)
        data=outcome[mode]=dict(full=full)
        if full["possible"]:
            continue
        lo,hi=0,len(times)-1
        assert test(*inputs(times[lo]),mixed)["possible"]
        while hi-lo>1:
            mid=(hi+lo)//2
            if test(*inputs(times[mid]),mixed)["possible"]: lo=mid
            else: hi=mid
        need,count=inputs(times[hi])
        schedule=test(*inputs(times[lo]),mixed)
        excluded=test(need,count,mixed)
        minimum=list(need)
        for j in range(len(minimum)):
            low,high=-1,minimum[j]
            while high-low>1:
                q=(low+high)//2
                trial=minimum.copy()
                trial[j]=q
                if test(tuple(trial),count,mixed)["possible"]: low=q
                else: high=q
            minimum[j]=high
        assert not test(tuple(minimum),count,mixed)["possible"]
        release={}
        for j,n in enumerate(minimum):
            if n:
                trial=minimum.copy()
                trial[j]-=1
                release[DRIVERS[j]]=test(tuple(trial),count,mixed)["possible"]
        assert all(release.values())
        gifts={str(r):test(need,count,mixed,(r,))["possible"] for r in DRIVERS}
        gifts["all"]=test(need,count,mixed,DRIVERS)["possible"]
        data.update(first_failed_ns=times[hi],previous_event_ns=times[lo],need=need,prefill_count=count,
                    before=schedule,first=excluded,minimal=minimum,release_one=release,free_purchases=gifts)
    with output.open("x") as f:
        json.dump(dict(sources={str(path):digest(path) for path in (RAW,BASE/"critical.json",BASE/"prices.json",
                       Path("evidence/226/measure.json"))},rows=DRIVERS,orders=order,horizons=limits,early=early,
                       pairs=pairs,arms=outcome,unique_solves=test.cache_info().misses,
                       scope="Any native, free accurate context-copy, or separately paid 13-slot draft can start at "
                             "each verified anchor. Correct verification width can be shortened with hindsight. The "
                             "other four decode streams are free. All times use the stated exclusive-prefill menu."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("flexible","fixed","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.flexible,args.fixed,args.output)
