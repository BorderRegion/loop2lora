"""A hand-checkable capacity witness for the first failure, independent of the interleaving solver."""
import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_matched_prices import matched


def main(critical, cutoff, output):
    _,p,_,_=matched()
    src=json.loads(critical.read_bytes())
    result=json.loads(cutoff.read_bytes())
    end=result["first_impossible_event_ns"]
    r,idx=result["trigger"][0]
    start=p.by[r].release
    forced=[i for i in src["order"] if p.by[i].release>=start and p.by[i].first_due<=end]
    pre=sum(p.pref[i] for i in forced)
    total=end-start
    # Inspect just the two clients with mandatory successors by this deadline.
    checks={}
    for name,quotas in (("all_due",result["successors_at_event"]),("minimal",result["deletion_minimal_successors"])):
        required={}
        for row,j in quotas.items():
            if not j:
                continue
            i=int(row)
            assert i in forced and p.by[i].first_due+j*p.by[i].gap<=end
            # A proposal with no correct first input cannot add a useful second position to this block.
            menu=src["copy"]["13"]["rows"][row]["candidates"]
            assert all(a["matched"]==0 for a in menu[:j-1])
            required[i]=j*p.by[i].depth
        assert len(required)==2 and p.core[2]<2*p.core[1] and all(a<=b for a,b in zip(p.core,p.core[1:]))
        few,many=sorted(required.values())
        ways=[k*p.core[2]+(many+few-2*k)*p.core[1] for k in range(few+1)]
        core=min(ways)
        assert ways.index(core)==few
        lack=pre+core-total
        assert lack>0
        checks[name]=dict(cells=required,optimistic_double_ticks=few,optimistic_single_ticks=many-few,
                          minimum_core_ns=core,available_core_ns=total-pre,deficit_ns=lack,
                          core_only_relief_fraction=lack/core,total_relief_fraction=lack/(core+pre))
    with output.open("x") as f:
        json.dump(dict(parent=digest(cutoff),start_ns=start,end_ns=end,duration_ns=total,
                       forced_prefill_ns={i:p.pref[i] for i in forced},required_prefill_ns=pre,
                       core_one_ns=p.core[1],core_two_ns=p.core[2],checks=checks,
                       scope="All charged prefills release and must complete within this interval. Exclusive splitting "
                             "preserving their total cost cannot recover the deficit. Actual simultaneous prefill and "
                             "decode, a different tariff, or a different correct precursor can change this witness."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("critical","cutoff","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.critical,args.cutoff,args.output)
