"""Check ancestry, rollback and native audits for the same three requests under competing slot policies."""

import argparse
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median

from elastic_slot_prices import SlotPrices


def summarize(arm, refs, prices, depth):
    levels=[[] for _ in refs]
    head=[0]*len(refs)
    latest=None
    spans=[]
    extra=Counter()
    paid=[0]*depth
    waste=[0]*depth
    selected_ticks=0
    for t,tick in enumerate(arm["ticks"]):
        work=tick["rows"]
        owners={(s,v) for s,v,i in work}
        active={s for s,v,i in work}
        if sum(tick["physical_widths"])!=len(work) or len({(s,i) for s,v,i in work})!=len(work):
            raise ValueError("invalid physical dispatch or duplicated position")
        if "allocation" in tick:
            allocation=tick["allocation"]
            elected={tuple(row) for row in allocation["optional"]}
            mandatory={(s,v,i) for s,v,i in work if i==head[s]}
            if (len(mandatory)!=len(active) or len(active)!=allocation["roots"] or
                    elected & mandatory or elected | mandatory!={tuple(row) for row in work}):
                raise ValueError("optional positions do not partition the actual work")
            max_history=max(refs[s]["length"]+head[s]+1 for s in active)
            l=prices.length(max_history)
            actual_l=prices.length(max(refs[s]["length"]+i+1 for s,v,i in work))
            base=prices.cost(l,len(active),len(active))
            bill=prices.cost(actual_l,len(owners),len(work))
            if (l,base,bill)!=(allocation["length_ceiling"],allocation["base_ns"],allocation["estimated_ns"]) or 100*bill>105*base:
                raise ValueError("executed allocation outside the registered price rule")
            extra.update(s for s,v,i in elected)
            selected_ticks+=bool(elected)
        for s,v,i in work:
            if i==len(levels[s]):
                levels[s].append(0)
            if i>=len(levels[s]) or i<head[s] or levels[s][i]!=v or any(k<=v for k in levels[s][:i]):
                raise ValueError("a live ancestor lacked this visit's KV")
            levels[s][i]+=1
            paid[v]+=1
        lost=[0]*depth
        clocks=[]
        for s,v,i,word,reject in tick["readouts"]:
            if [s,v,i] not in work or i>=len(levels[s]):
                raise ValueError("readout on an expired branch")
            if reject:
                if i+1==len(levels[s]):
                    raise ValueError("rollback without a descendant")
                for count in levels[s][i+1:]:
                    for j in range(count):
                        lost[j]+=1
                del levels[s][i+1:]
            if v==depth-1:
                if i!=head[s] or refs[s]["words"][i+1]!=word:
                    raise ValueError("out-of-order or incorrect target commit")
                clocks.append(arm["clients"][s]["deliveries_ns"][i])
                head[s]+=1
        if lost!=tick["discarded_visits"]:
            raise ValueError("discarded visits differ from invalidated ancestry")
        waste=[x+y for x,y in zip(waste,lost,strict=True)]
        if len(active)!=len(refs):
            latest=None
        elif clocks:
            if latest is not None:
                old_tick,old_ns=latest
                spans.append((max(clocks)-old_ns,t-old_tick))
            latest=t,max(clocks)
    commits=sum(head)
    if any(n-w!=commits for n,w in zip(paid,waste,strict=True)):
        raise ValueError("visit credits failed to reconcile")
    gaps=[]
    on_time=0
    for c,ref,n in zip(arm["clients"],refs,head,strict=True):
        times=c["deliveries_ns"]
        if c["words"]!=ref["words"] or n!=len(times) or times!=sorted(times):
            raise ValueError("invalid native delivery sequence")
        local=[b-a for a,b in zip([0]+times,times)]
        gaps.extend(local)
        on_time+=max(local,default=0)<=ref["itl_ns"]
    gaps.sort()
    return dict(block=arm["block"],policy=arm["policy"],commits=commits,paid_by_visit=paid,waste_by_visit=waste,
                readouts=arm["readouts"],passes=len(arm["ticks"]),elapsed_ns=arm["elapsed_ns"],
                tokens_per_s=commits*1e9/arm["elapsed_ns"],capture_ms=arm["capture_ms"],
                itl_p95_ns=gaps[ceil(.95*len(gaps))-1],all_itl_pass=on_time,
                optional_by_slot=dict(sorted(extra.items())),ticks_with_optional=selected_ticks,
                three_request_clock=dict(complete_intervals=len(spans),passes=sum(n for _,n in spans),
                    mean_ns_per_pass=sum(t for t,_ in spans)/sum(n for _,n in spans),
                    median_interval_ns_per_pass=median(t/n for t,n in spans)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("service","prices","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    raw=args.service.read_bytes()
    menu=args.prices.read_bytes()
    records=[json.loads(line) for line in raw.splitlines()]
    setup=records[0]
    if records[-1]["kind"]!="complete" or hashlib.sha256(menu).hexdigest()!=setup["slot_prices_sha256"]:
        raise ValueError("incomplete or mismatched source")
    refs=[next(r for r in records if r["kind"]=="reference" and r["row"]==rid) for rid in setup["group"]]
    prices=SlotPrices(json.loads(menu))
    panels=[]
    for arm in (r for r in records if r["kind"]=="service"):
        for ref in refs:
            audit=next(r for r in records if r["kind"]=="audit" and
                       (r["block"],r["policy"],r["row"])==(arm["block"],arm["policy"],ref["row"]))
            observed=[(x["word"],x["logits_sha"],x["kv_sha"]) for x in audit["checks"]]
            if not audit["matched"] or observed!=list(zip(ref["words"][1:],ref["logits"],ref["kv"],strict=True)):
                raise ValueError("unverified native suffix")
        panels.append(summarize(arm,refs,prices,setup["depth"]))
    if [[r["policy"] for r in panels if r["block"]==b] for b in range(len(setup["rounds"]))]!=setup["rounds"]:
        raise ValueError("registered arm orders changed")
    with args.output.open("x") as out:
        json.dump(dict(source=args.service.name,sha256=hashlib.sha256(raw).hexdigest(),rows=panels,
                       scope="Two orders, same three prefilled requests, actual client clocks. The three-request "
                             "pass price uses differences between last actual deliveries on successive committing "
                             "ticks; it includes readout, control and capture and is not an isolated kernel price."),
                  out,allow_nan=False,separators=(",",":"))
        out.write("\n")
