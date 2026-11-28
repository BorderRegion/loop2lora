"""Which missing termination facts can separate a real-arrival benchmark from its two archived extremes."""
import argparse
from functools import cache
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_whole_inputs import data, full_window, outcome, prices


def serial_witness(offers, sizes, pref, one):
    states={0:(0,())}
    for o in offers:
        updated=states.copy()
        for k,(last,group) in states.items():
            start=max(last,o.release)
            first=start+pref[o.row]
            if first>o.first_due:
                continue
            assert one[o.depth]<=o.gap
            finish=first+(sizes[o.row]-1)*one[o.depth]
            if k+1 not in updated or finish<updated[k+1][0]:
                updated[k+1]=finish,group+((o.row,start,first,finish,sizes[o.row]),)
        states=updated
    return list(states[max(states)][1])


def deletion_constraints(groups, missing, target):
    unique={}
    for _,rows in groups.items():
        ids=tuple(sorted(set(rows)&missing))
        deficit=len(rows)-target
        if deficit>0:
            assert deficit<=len(ids)
            unique[ids]=max(unique.get(ids,0),deficit)
    sets=[(set(g),d) for g,d in unique.items()]
    constraints = [
        (sorted(ids), deficit) for ids, deficit in sets
        if not any(other <= ids and required >= deficit and (other, required) != (ids, deficit)
                   for other, required in sets)
    ]
    active=tuple(sorted(set(r for g,_ in constraints for r in g)))
    deficits=tuple(d for _,d in constraints)

    @cache
    def solve(i,need):
        if not any(need):
            return ()
        if i==len(active):
            return None
        r=active[i]
        rest=tuple(max(0,n-int(r in g)) for n,(g,_) in zip(need,constraints))
        candidates=[]
        skip=solve(i+1,need)
        if skip is not None:
            candidates.append(skip)
        if rest!=need:
            take=solve(i+1,rest)
            if take is not None:
                candidates.append((r,*take))
        return min(candidates,key=lambda v:(len(v),v)) if candidates else None
    selected=solve(0,deficits)
    return dict(missing_rows=sorted(missing),covers=constraints,min_distinct_observations=len(selected),
                one_minimum_selection=selected,
                meaning="Necessary to invalidate all listed early-EOS ordinary witnesses above the long-tail upper. "
                        "Deleting a queried stream keeps every unqueried member schedulable by idling its work.")


def reconcile(folder,output):
    load=lambda n:json.loads((folder/(n+".json")).read_bytes())
    reserve,blocks,bound,tight=map(load,("reserve","blocks","bound","tight"))
    refs,tapes,core,head,_,observed,_=data()
    one={d:d*core[1]+head[1] for d in (4,8)}
    panels={}
    for q in (2,3):
        for scale in (1,20):
            os=full_window(q,scale)
            missing={o.row for o in os if o.row not in tapes}
            for price in ("dev","paid"):
                pref=prices(os,observed,price)
                root=f"q{q}/x{scale}/all/{price}"
                upper=min(log["panels"][root+"/cap/given"]["upper"] for log in (bound,tight))
                early={o.row:outcome(o,refs,"earliest") for o in os}
                high={o.row:outcome(o,refs,"cap") for o in os}
                groups={k.rsplit("/",1)[1]: v["passed"] for k,v in reserve["panels"].items()
                        if k.startswith(root+"/earliest/")}
                for k,v in blocks["ordered"][root+"/earliest"].items():
                    groups["ordered_"+k]=[c["row"] for c in v["clients"]]
                extra=deletion_constraints(groups,missing,upper)
                def attempt(minimum):
                    sizes={o.row:max(early[o.row],min(high[o.row],minimum)) for o in os}
                    return serial_witness(os,sizes,pref,one)
                lo,hi=0,max(high.values())+1
                while lo+1<hi:
                    mid=(lo+hi)//2
                    if len(attempt(mid))>upper:
                        lo=mid
                    else:
                        hi=mid
                known={o.row:len(refs[o.row]["words"]) for o in os if o.row in refs and o.row in missing}
                first=lambda o:max(0,min(o.cap,lo)-known.get(o.row,0))
                panels[root]=dict(capped_oracle_upper=upper,earliest_causal_and_ordinary=groups,
                        earliest_compatible_lengths=early,known_partial=known,deletion=extra,
                        common_length_floor=dict(largest=lo,positive=attempt(lo) if lo else [],
                            next_value=hi,at_next=len(attempt(hi)),from_fresh_uncached_native_serial_ns=sum(
                            pref[o.row]+max(0,min(o.cap,lo)-1)*one[o.depth] for o in os
                            if o.row in missing and first(o)>0) if lo else 0))
    with output.open("x") as f:
        json.dump(dict(panels=panels,inputs={n:digest(folder/n) for n in ("reserve.json","blocks.json","bound.json","tight.json")},
                       scope="Hypothetical legal termination lengths for the missing stream outputs, keeping every "
                             "observed Ouro prefix fixed. These are identification limits of this archive, not "
                             "alternate outputs produced by the same fixed seed, nor a performance estimate."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    reconcile(args.folder,args.output)
