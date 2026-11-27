"""Bound complete-request successes at the first possible extra slot on an observed mandatory service clock."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from elastic_slot_prices import SlotPrices


def window(records, prices, quarter):
    rows=[r for r in records if r.get("quarter")==quarter]
    offers={r["row"]:r for r in rows if r["kind"]=="arrival"}
    clients={r["row"]:r for r in rows if r["kind"]=="served"}
    rejected={r["row"]:r["time_ns"] for r in rows if r["kind"]=="rejected"}
    summary=next(r for r in rows if r["kind"]=="window")
    if len(offers)!=48 or len(clients)+len(rejected)!=len(offers):
        raise ValueError("missing full workload")
    if set(clients)!={r["row"] for r in rows if r["kind"]=="audit" and r["matched"]}:
        raise ValueError("service lacked complete native audits")
    owners={}
    previous=0
    cut=None
    histogram=Counter()
    for r in rows:
        if r["kind"]=="admitted":
            owners[r["slot"]]=r["row"]
            previous=max(previous,r["start_ns"])
        if r["kind"]=="prefill_yield":
            previous=max(previous,r["end_ns"])
        if r["kind"]!="tick":
            continue
        work=r["work"]
        roots=len(work)
        if len({slot for slot,_,_ in work})!=roots:
            raise ValueError("reference included speculative cells")
        ceiling=prices.length(max(pos+1 for _,_,pos in work))
        possible=(ceiling is not None and
                  100*prices.cost(ceiling,roots,roots+1)<=105*prices.cost(ceiling,roots,roots))
        histogram[roots,str(ceiling),possible]+=1
        if possible and cut is None:
            active=[owners[s] for s,_,_ in work]
            # The current dispatch's own end clock is deliberately excluded.
            lower=max(previous,*(clients[rid]["deliveries_ns"][0] for rid in active))
            if lower>r["host_return_ns"]:
                raise ValueError("prefix clock lies after the eligible dispatch")
            cut=dict(time_lower_ns=lower,active=active,work=work,length_ceiling=ceiling)
        previous=max(previous,r["host_return_ns"])
    result=dict(quarter=quarter,actual_successes=summary["fully_on_time"],cut=cut,
                occupancy=[[a,l,ok,n] for (a,l,ok),n in sorted(histogram.items())])
    if cut is None:
        result.update(upper=summary["fully_on_time"],reason="no extra slot was admissible on any reference tick")
        return result
    t=cut["time_lower_ns"]
    excluded={}
    for rid,offer in offers.items():
        if rid in rejected and rejected[rid]<=t:
            excluded[rid]="already_rejected"
            continue
        client=clients.get(rid)
        past=[x for x in client["deliveries_ns"] if x<=t] if client else []
        if (past[0] if past else t)>offer["ttft_due_ns"]:
            excluded[rid]="irreversible_ttft"
            continue
        if not past:
            continue
        finished=len(past)==len(client["words"])
        gaps=[b-a for a,b in zip(past,past[1:])]
        if not finished:
            gaps.append(t-past[-1])
        if max(gaps,default=0)>offer["itl_limit_ns"]:
            excluded[rid]="irreversible_itl"
    result.update(excluded=excluded,upper=len(offers)-len(excluded),
                  future_arrivals=sum(r["external_ns"]>t for r in offers.values()))
    if result["upper"]<result["actual_successes"]:
        raise ValueError("bound excluded the feasible reference")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prices",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    args=p.parse_args()
    raw=args.prices.read_bytes()
    prices=SlotPrices(json.loads(raw))
    panels=[]
    for path in args.logs:
        data=path.read_bytes()
        records=[json.loads(s) for s in data.splitlines()]
        if records[-1]["kind"]!="complete" or records[0].get("smoke") or not records[0].get("slots"):
            raise ValueError("expected full arriving multi-request service")
        panels.append(dict(file=path.name,sha256=hashlib.sha256(data).hexdigest(),
                           windows=[window(records,prices,q) for q in records[0]["quarters"]]))
    with args.output.open("x") as out:
        json.dump(dict(price_sha256=hashlib.sha256(raw).hexdigest(),scope="Same mandatory prefix clock, "
                       "prefill/admission decisions and price policy before the first admissible extra slot. "
                       "After that cut grant arbitrary timing, admissions and free work. Missing longer-context "
                       "prices disable this implementation; this is not a general hardware bound.",
                       panels=panels),out,separators=(",",":"),allow_nan=False)
        out.write("\n")
