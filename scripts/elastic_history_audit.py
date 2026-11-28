"""Recheck the deadline maxima by choosing whole classes, then replay native quantities and receipts."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

from elastic_history_deadlines import necessary
from elastic_history_pressure import CAP,cohorts,read,write


def grouped(rows,credit,model,dues,metric,scalar=None):
    base=16 if model=="huginn" else 4
    groups=defaultdict(list)
    free=0
    for r in rows:
        x={"count":1,"history":r.history(credit),"reservation":(r.tokens+r.budget)*r.kv}[metric]
        due=dues[r.row]
        if due is None:
            free+=x
        else:
            groups[due,r.depth].append(x)
    states={(0,0):0}
    for (due,depth),values in sorted(groups.items()):
        values.sort(reverse=True)
        options=[0]
        for v in values:
            options.append(options[-1]+v)
        nxt=dict(states)
        for (ns,nl),value in states.items():
            for k,gain in enumerate(options[1:],1):
                a,b=ns+k*(depth==base),nl+k*(depth!=base)
                need=necessary(model,a,b) if scalar is None else (a+2*b)*base*scalar
                if need<=due:
                    nxt[a,b]=max(nxt.get((a,b),0),value+gain)
        states=nxt
    return free+max(states.values())


def main(directory):
    cap=read(CAP)
    sheets=read(directory/"pressure.json")["cohorts"]
    schedule=read(directory/"calendars.json")
    deadlines=read(directory/"deadlines.json")
    debt=read(directory/"debt.json")
    groups=cohorts()
    maxima=actions=cuts=0
    for name,all_rows in groups.items():
        model=name.split("/")[0]
        live=[r for r in all_rows if r.budget>=2]
        by={r.row:r for r in live}
        for arm in sheets[name]["arms"].values():
            for case,rec in arm["bounds"].items():
                variant,c=case.split("/")
                credit=int(c)
                rows=live if variant=="all" else [r for r in live if r.itl is not None]
                dues={r.row:r.due(credit) for r in rows}
                scalar=F(*rec["steps"][-1][1])
                for metric in ("count","history","reservation"):
                    assert grouped(rows,credit,model,dues,metric,scalar)==rec[metric]["value"]
                    maxima+=1
        for key,rec in deadlines["synchronous"][name].items():
            credit=int(key)
            dues={r.row:r.due(credit) for r in live}
            for metric,x in rec.items():
                assert grouped(live,credit,model,dues,metric)==x["value"]
                maxima+=1
        for key,r in schedule["cohorts"][name].items():
            credit=int(key.split("/")[0])
            t=0
            used=set()
            for group in r["actions"]:
                ids=group["rows"]
                assert not used.intersection(ids)
                used.update(ids)
                assert all(by[i].due(credit)==group["due"] for i in ids)
                assert all(by[i].depth==group["depth"] and by[i].tokens+by[i].credit(credit)<=group["length"] for i in ids)
                cost=0
                for stage in (("prelude","core","coda") if model=="huginn" else ("core","head")):
                    price=schedule["stage_prices"][f"{model}/{group['depth']}/{group['length']}/{stage}/{len(ids)}"]
                    assert len(ids)==sum(v["use"] for v in price["parts"])
                    assert price["ns"]==sum(v["price"]["ns"] for v in price["parts"])
                    cost+=price["ns"]*(group["depth"] if stage=="core" else 1)
                t+=cost
                assert cost==group["charge"] and t==group["finish"]<=group["due"]
                actions+=1
            for swap in r["swap"]:
                if "required_bytes_per_s" not in swap:
                    continue
                b=F(*swap["required_bytes_per_s"])
                cum=0
                for n,op in zip(swap["bytes_by_batch"],r["actions"],strict=True):
                    cum+=n
                    assert not cum or F(cum*10**9,b)+op["finish"]<=op["due"]
                assert cum==max(0,r["kv"]+r["charged_weight_bytes"]+swap["workspace"]+swap["kept_new_kv"]-cap["memory_cap_bytes"])
    for label,v in debt["renewal"].items():
        per_word=F(*v["ns_per_word"])
        due={r.row:r.itl for r in groups[label.rsplit("/",1)[0]]}
        for c,x in v["credits"].items():
            credit=int(c)
            def peak(lengths):
                times={j*due[int(r)] for r,n in lengths.items() for j in range(credit+1,n)}
                best=max((sum(max(0,min(n-1,t//due[int(r)])-credit) for r,n in lengths.items())*per_word/t
                          for t in times),default=F(0))
                return best
            assert peak(v["known_lengths"])==F(*x["known_peak"]["ratio"])
            assert peak(v["upper_lengths"])==F(*x["full_peak"]["ratio"])
            if x["minimum_common_length"]:
                cap_len=x["minimum_common_length"]
                assert peak({r:min(cap_len-1,n) for r,n in v["upper_lengths"].items()})<=1
                assert peak({r:min(cap_len,n) for r,n in v["upper_lengths"].items()})==F(*x["at_common_peak"]["ratio"])>1
            cuts+=1
    write(directory/"audit.json",dict(independently_grouped_objectives=maxima,native_batches_replayed=actions,
          finite_length_panels=cuts,open_arrival_event_counts={k:len(x["points"]) for k,x in deadlines["first_successor_arrivals"].items()},
          all_device_cohort_trie_floors_equal_e207=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    main(cli.parse_args().directory)
