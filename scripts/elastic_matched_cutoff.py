"""Find the first jointly impossible prefix and locate the requests that would need a different source."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_matched_prefix import operations,solve
from elastic_matched_prices import matched


def main(critical,proof,lib,output):
    _,p,_,_=matched()
    data=json.loads(critical.read_bytes())
    order=data["order"]
    rows=sorted(map(int,data["pinned"]))
    records=data["copy"]["13"]["rows"]
    targets={r:records[str(r)]["critical_successors"] for r in rows}
    events=sorted({p.by[r].first_due for r in order} |
                  {p.by[r].first_due+j*p.by[r].gap for r in rows for j in range(1,targets[r]+1)})

    def obligations(t):
        return {r:min(targets[r],max(0,(t-p.by[r].first_due)//p.by[r].gap)) for r in rows}

    def try_case(t,quota,gifts=(),anchors=()):
        needed={r for r in order if p.by[r].first_due<=t}|{r for r,j in quota.items() if j}
        booked=order[:1+max((order.index(r) for r in needed),default=-1)]
        seq=[]
        for r in rows:
            item=records[str(r)]|dict(critical_successors=quota[r])
            if r in gifts or anchors:
                item=item|dict(candidates=[a|dict(matched=max(1,a["matched"]))
                                if r in gifts or (r,a["anchor"]) in anchors else a for a in item["candidates"]])
            seq.append(operations(p,r,"free_copy",13,item))
        return solve(lib,p,booked,rows,seq)

    history={}
    def test(i):
        t=events[i]
        if t not in history:
            history[t]=try_case(t,obligations(t))
        return history[t]["possible"]

    assert not test(len(events)-1) and test(0)
    lo,hi=0,len(events)-1
    while hi-lo>1:
        mid=(hi+lo)//2
        if test(mid):
            lo=mid
        else:
            hi=mid
    t=events[hi]
    full=obligations(t)
    owners=[(r,j) for r in rows for j in range(1,targets[r]+1) if p.by[r].first_due+j*p.by[r].gap==t]
    owners.extend((r,0) for r in order if p.by[r].first_due==t)
    one_less={r:try_case(t,full|{r:max(0,full[r]-1)})["possible"] for r in rows if full[r]}
    # A small independent failing subset at this time. Each coordinate is a recorded output obligation.
    minimum=full.copy()
    for r in rows:
        low,high=-1,minimum[r]
        while high-low>1:
            j=(low+high)//2
            if try_case(t,minimum|{r:j})["possible"]:
                low=j
            else:
                high=j
        minimum[r]=high
    assert not try_case(t,minimum)["possible"]
    assert all(try_case(t,minimum|{r:j-1})["possible"] for r,j in minimum.items() if j)
    gifts={}
    for count in range(1,len(rows)+1):
        for group in combinations(rows,count):
            result=try_case(events[-1],targets,group)
            gifts[",".join(map(str,group))]=dict(possible=result["possible"],latest_start_ns=result["latest_start_ns"])
    # The first failing obligation has nine successors, hence just eight candidate inputs can help it.
    driver,ordinal=owners[0]
    early=[(driver,a["anchor"]) for a in records[str(driver)]["candidates"] if a["anchor"]<ordinal-1 and not a["matched"]]
    one_gift={}
    for anchor in early:
        one_gift[anchor[1]]=dict(short=try_case(t,full,anchors=[anchor])["possible"],
                                 three_prefixes=try_case(events[-1],targets,anchors=[anchor])["possible"])
    early_only=try_case(events[-1],targets,anchors=early)["possible"]
    with output.open("x") as f:
        json.dump(dict(parent=digest(proof),critical_source=digest(critical),previous_event_ns=events[lo],
                       first_impossible_event_ns=t,trigger=owners,successors_at_event=full,
                       release_one_earlier=one_less,deletion_minimal_successors=minimum,
                       previous_feasible=history[events[lo]],first_excluded=history[t],perfect_next_input_gifts=gifts,
                       one_missing_next_input=one_gift,all_early_inputs_only=early_only,
                       scope="A prefix tests only mandatory prefills up to the last prerequisite and obligations due "
                             "by the event. The minimal vector is coordinate-wise, not an attribution of failure to one "
                             "word. Gifts add a correct next input wherever an observed suffix copy falls short. "
                             "All additional target positions and all heads remain free in these tests."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("critical","proof","lib","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    main(args.critical,args.proof,args.lib,args.output)
