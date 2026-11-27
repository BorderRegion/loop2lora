"""Recheck every stored exclusion and replay the four priced dispatches with bounded delivery queues."""

import argparse
from bisect import bisect_right
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from elastic_arrival_dual import check,epochs,milestone_slots,requirements,useful_slots
from elastic_arrival_envelope import analyze,digest,gold,lane
from elastic_arrival_schedule import costs,load_refs,prefill_prices


def largest(offers,excluded):
    masks=[sum(1<<i for i,o in enumerate(offers) if o.row in group) for group in excluded]
    ok=[m for m in range(1,1<<len(offers),2) if not any(m&b==b for b in masks)]
    size=max((m.bit_count() for m in ok),default=0)
    return sorted([o.row for i,o in enumerate(offers) if (1<<i)&m] for m in ok if m.bit_count()==size)


def verify(envelope,dual,offers,end,known,pref,price):
    checks=0
    for missing,panels in envelope["panels"].items():
        for name,p in panels.items():
            src,width=name.split("_")
            k=int(width)
            lanes={o.row:lane(o,end,known[o.row],missing,src) for o in offers}
            eliminated=[]
            for c in p["minimal_exclusions"]:
                group=[o for o in offers if o.row in c["rows"]]
                start=min(o.release for o in group)
                n=h=0
                for o in group:
                    t,heights=lanes[o.row]
                    m=bisect_right(t,c["due_ns"])
                    n+=o.depth*m
                    h=max(h,heights[m])
                a,b,d=c["work_pass_price"]
                assert d>0 and min(a,b)>=0 and all(a*w+b<=d*price[w] for w in range(1,min(64,len(group)*k)+1))
                assert (c["start_ns"],c["cells"],c["passes"])==(start,n,h)
                assert a*n+b*h>d*(c["due_ns"]-start)
                eliminated.append(c["rows"])
                checks+=1
            assert largest(offers,eliminated)==sorted(p["maximum_candidate_sets"])
    weighted=0
    for label,panels in dual["panels"].items():
        for case,p in panels.items():
            parts=case.split("_")
            src,k=parts[-2],int(parts[-1])
            live=parts[0]=="live"
            probe=int(src[4:]) if src.startswith("read") else None
            if probe is not None:
                src="shallow"
            rows=requirements(offers,end,known,src,prefill_prices(label,pref),k if live else None,probe)
            old=envelope["panels"]["early"][p["base_case"]]
            eliminated=[c["rows"] for c in old["minimal_exclusions"]]
            for c in p["certificates"]:
                group=[r for r in rows if r["row"] in c["rows"]]
                value,supply=check(group,epochs(group),k,price,c["weights"])
                assert value>supply and str(value)==c["demand"] and str(supply)==c["supply"]
                eliminated.append(c["rows"])
                weighted+=1
            assert largest(offers,eliminated)==sorted(p["maximum_candidate_sets"])
    # Compare the price of every possible useful width to direct enumeration of row assignments.
    tests=0
    for active_count,k in product(range(1,5),range(1,5)):
        for work,span in [([9,4,7,0],[4,13,2,8]),([0,4,4,5],[10,0,4,1])]:
            best=[0]*(active_count*k+1)
            for counts in product(range(k+1),repeat=active_count):
                w=sum(counts)
                best[w]=max(best[w],sum(work[i]*n+span[i]*(n>0) for i,n in enumerate(counts)))
            slots=useful_slots(work,span,range(active_count),k)
            assert best==[sum(x for x,_ in slots[:w]) for w in range(len(slots)+1)]
            sub=[dict(row=i//2) for i in range(active_count)]
            tied=milestone_slots(sub,work,span,range(active_count),k)
            groups=(active_count+1)//2
            costs=[0]*(groups*k+1)
            for counts in product(range(k+1),repeat=groups):
                value=sum(work[i]*counts[i//2]+span[i]*(counts[i//2]>0) for i in range(active_count))
                costs[sum(counts)]=max(costs[sum(counts)],value)
            assert costs==[sum(x for x,_ in tied[:w]) for w in range(len(tied)+1)]
            tests+=1
    return dict(work_and_span=checks,weighted=weighted,small_slot_enumerations=tests)


def release(ready,first_due,gap,capacity):
    # A buffer with C places must release token i upon the arrival of token i+C at the latest.
    # The implementation can fire on arrival/overflow, a per-client timer, or the final EOS.
    deliveries=[]
    for i,r in enumerate(ready):
        clock=first_due if not i else deliveries[-1]+gap
        overflow=ready[min(i+capacity,len(ready)-1)]
        t=min(clock,overflow)
        if t<r:
            return None
        deliveries.append(t)
    return deliveries


def least_buffer(ready,o):
    earliest=list(ready)
    for i in range(len(earliest)-2,-1,-1):
        earliest[i]=max(ready[i],earliest[i+1]-o.gap)
    assert earliest[0]<=o.first_due
    cap=max(bisect_right(ready,r)-bisect_right(earliest,r) for r in ready)
    assert release(ready,o.first_due,o.gap,cap) is not None
    assert not cap or release(ready,o.first_due,o.gap,cap-1) is None
    return dict(minimum_held=cap,minimum_worst_holding_ns=max(t-r for t,r in zip(earliest,ready)),
                earliest_feasible_first_ns=earliest[0],bounded_32=release(ready,o.first_due,o.gap,32) is not None)


def reprice(events,offers,end,pref,core,head,tax=0,guest=0,raw=False):
    byrow={o.row:o for o in offers}
    ready={}
    now=offers[0].release
    for e in events:
        if e[0]=="prefill":
            rid=e[1]
            now=max(now,byrow[rid].release)+pref[rid]+(guest if rid==14123 else 0)
            ready[rid]=[now]
        else:
            _,_,_,roots,children,optional,terminal=e
            now+=core[len(roots)+len(children)]+head[len(optional)+len(terminal)]+tax
            for rid in terminal:
                ready[rid].append(now)
        if raw:
            assert now==(e[3] if e[0]=="prefill" else e[2])
    violation,rid,index=max((t-min(end,byrow[rid].first_due+i*byrow[rid].gap),rid,i)
                            for rid,ts in ready.items() for i,t in enumerate(ts))
    return violation,rid,index,ready


def test_budget(fn):
    lo,hi=0,1
    assert fn(0)[0]<=0
    while fn(hi)[0]<=0:
        hi*=2
    while hi-lo>1:
        m=(lo+hi)//2
        if fn(m)[0]<=0:
            lo=m
        else:
            hi=m
    over,rid,index,_=fn(hi)
    return dict(maximum_extra_ns=lo,first_excluded_ns=hi,binding_row=rid,output_index=index,over_ns=over)


def check_dispatch(events,refs,core,head,gate,probe):
    state={}
    for e in events:
        if e[0]=="prefill":
            rid=e[1]
            state[rid]=[1,0,None,0]
            continue
        _,start,finish,roots,children,opts,terms=e
        assert len(set(roots))==len(roots) and set(children)<=set(roots)
        assert finish-start==core[len(roots)+len(children)]+head[len(opts)+len(terms)]
        for rid in roots:
            i,r,guess,shadow=state[rid]
            depth=refs[rid]["depth"]
            if rid in children:
                assert guess is not None and shadow<r
                shadow+=1
            r+=1
            if rid in opts:
                offset=depth//2 if probe=="half" else depth-1 if probe=="late" else probe
                assert r==offset and 1<=r<depth and guess is None
                guess=refs[rid]["reads"][i-1][r-1]
            if r==depth:
                assert rid in terms and refs[rid]["words"][i]==refs[rid]["reads"][i-1][-1]
                r=shadow if guess==refs[rid]["words"][i] else 0
                i+=1
                guess,shadow=None,0
            else:
                assert rid not in terms
            state[rid]=[i,r,guess,shadow]
    assert all(s[0]==len(refs[rid]["words"]) for rid,s in state.items())
    assert sorted(state)==sorted(gate)


def main(args):
    e,d,s=[json.loads(p.read_bytes()) for p in (args.envelope,args.dual,args.schedule)]
    for doc in (e,d,s):
        assert all(digest(Path(name))==hash_value for name,hash_value in doc["sources"].items())
    offers,end,estimates,core,head=costs()
    known=gold(args.logs)
    refs=load_refs(args.logs)
    checks=verify(e,d,offers,end,known,estimates,core)
    pref=prefill_prices("dev",estimates)
    byrow={o.row:o for o in offers}
    witnesses={}
    for arm,events in s["dev_tick_witnesses"].items():
        best=s["panels"]["dev"][arm]["best"]
        check_dispatch(events,refs,core,head,best["rows"],best["probe"])
        excess,_,_,ready=reprice(events,offers,end,pref,core,head,raw=True)
        assert excess<=0
        buffers={r:least_buffer(ts,byrow[r]) for r,ts in ready.items()}
        item=dict(rows=best["rows"],buffers=buffers,
                  per_core_tick=test_budget(lambda v:reprice(events,offers,end,pref,core,head,tax=v)))
        if 14123 in ready:
            change=test_budget(lambda v:reprice(events,offers,end,pref,core,head,guest=v))
            item.update(guest_increment=change,maximum_guest_prefill_ns=pref[14123]+change["maximum_extra_ns"])
        witnesses[arm]=item
    buffer_tests=0
    for ts in combinations_with_replacement(range(5),3):
        for first,gap,cap in product((1,2),(1,2),range(3)):
            ok=any(times[0]<=first and max(v-u for u,v in zip(times,times[1:]))<=gap
                   and all(r<=t for r,t in zip(ts,times))
                   and all(bisect_right(ts,r)-bisect_right(times,r)<=cap for r in ts)
                   for times in combinations_with_replacement(range(5),3))
            assert (release(ts,first,gap,cap) is not None)==ok
            buffer_tests+=1
    early=gold([p for p in args.logs if p.name in ("long.jsonl","snapshot.jsonl")])
    base=analyze(offers,end,early,core,"given",64,"cap")
    rate=min(Fraction(t,w) for w,t in enumerate(core) if w)
    requests={}
    for o in offers:
        if o.row in early:
            continue
        alt=analyze(offers,end,{**early,o.row:dict(words=[0],complete=True)},core,"given",64,"cap")
        requests[str(o.row)]=dict(public_cap=o.cap,words_sufficient_even_at_width_64=int((end-o.release)//(o.depth*rate))+2,
                cap_upper=base["max_requests"],if_immediate_EOS_upper=alt["max_requests"],
                different_maximum_sets=base["maximum_candidate_sets"]!=alt["maximum_candidate_sets"])
    assert requests==json.loads(args.acquisition.read_bytes())
    out=dict(sources={str(p):digest(p) for p in [args.envelope,args.dual,args.schedule,args.acquisition,*args.logs]},
             certificates=checks,bounded_delivery_enumerations=buffer_tests,fixed_dispatch=witnesses)
    args.output.write_text(json.dumps(out,indent=2)+"\n")
    print(checks)
    for arm,w in witnesses.items():
        print(arm,w["per_core_tick"]["maximum_extra_ns"],w.get("maximum_guest_prefill_ns"),
              [(i,b["minimum_held"]) for i,b in w["buffers"].items()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","envelope","dual","schedule"):
        p.add_argument(name,type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    p.add_argument("--acquisition",type=Path,default=Path("evidence/217/acquisition.json"))
    main(p.parse_args())
