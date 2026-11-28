"""Independently invoice all 55 double-word choices and all eight-bit accuracy patterns at the first cutoff."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_matched_prices import matched
from elastic_source_program import fee


def invoice(p,order,r,s,parts,other_words,mixed,price,draft_heads):
    unbounded=10**20
    def moves(row,pieces):
        o=p.by[row]
        pos=0
        result=[]
        for w in pieces:
            if w==2:
                charged=fee(p.profiles,[o.prompt+pos],"2048_tail") if price=="public" else price
                result.append((0,draft_heads,charged,unbounded))
            for i in range(o.depth):
                terminal=i+1==o.depth
                result.append((w,w if terminal else 0,p.core[w],o.first_due+(pos+1)*o.gap if terminal else unbounded))
            pos+=w
        return [None]+result
    x=moves(r,parts)
    y=moves(s,[1]*other_words)
    last={}
    for k in range(len(order)+1):
        current={}
        active=set(order[:k])
        for i in range(len(x)):
            for j in range(len(y)):
                earliest=0 if (i,j,k)==(0,0,0) else unbounded
                if k and (i,j) in last:
                    row=order[k-1]
                    t=max(last[i,j],p.by[row].release)+p.pref[row]
                    if t<=p.by[row].first_due:
                        earliest=min(t,earliest)
                if i and r in active:
                    w,h,body,due=x[i]
                    t=current.get((i-1,j),unbounded)+body+p.head[h]
                    if t<=due:
                        earliest=min(earliest,t)
                if j and s in active:
                    _,h,body,due=y[j]
                    t=current.get((i,j-1),unbounded)+body+p.head[h]
                    if t<=due:
                        earliest=min(earliest,t)
                if i and j and r in active and s in active:
                    w,ax,body,dx=x[i]
                    v,ay,other,dy=y[j]
                    if w or mixed:
                        cost=p.core[w+v] if w else max(body,other)
                        t=current.get((i-1,j-1),unbounded)+cost+p.head[ax+ay]
                        if t<=min(dx,dy):
                            earliest=min(earliest,t)
                if earliest<unbounded:
                    current[i,j]=earliest
        last=current
    return (len(x)-1,len(y)-1) in last


def main(base,output):
    _,p,_,_=matched()
    read=lambda name:json.loads((base/(name+".json")).read_bytes())
    result=read("rescue")
    window=read("window")
    service=read("service")
    cases=result["all_zero_price"]
    r=result["driver"]
    other=[(int(n),j) for n,j in result["other_successors"].items() if j]
    (s,j),=other
    orders=result["mandatory_prefills"]
    from_anchors={}
    n=result["minimum_correct_purchases"]
    for count in range(5):
        for anchors in combinations(range(8),count):
            if any(b==a+1 for a,b in zip(anchors,anchors[1:])):
                continue
            pos=0
            parts=[]
            while pos<9:
                w=2 if pos in anchors else 1
                parts.append(w)
                pos+=w
            assert pos==9
            from_anchors["".join(map(str,parts))]=set(anchors)
    assert set(from_anchors)==set(cases)
    checks=0
    for encoding,indices in from_anchors.items():
        parts=tuple(map(int,encoding))
        for mode,mixed in (("split",False),("mixed",True)):
            assert invoice(p,orders,r,s,parts,j,mixed,"public",13)==(encoding in result["public_price_fitting_tilings"][mode])
            checks+=1
            if len(indices)==n and encoding in result["minimum_schedules"]:
                q=result["minimum_schedules"][encoding][mode]["maximum_body_with_no_readout_ns"]
                assert invoice(p,orders,r,s,parts,j,mixed,q,0) and not invoice(p,orders,r,s,parts,j,mixed,q+1,0)
                checks+=2
        assert invoice(p,orders,r,s,parts,j,False,0,0)==cases[encoding]
        checks+=1
    counts={"split":0,"mixed":0,"mixed_only":0}
    for bits in range(256):
        hits={i for i in range(8) if bits&(1<<i)}
        early=bool(hits&{0,1})
        split=early and bool(hits&{5,6})
        mixed=early and bool(hits&{5,6,7})
        for mode,possible in (("split",split),("mixed",mixed)):
            assert possible==any(from_anchors[t]<=hits for t in result["public_price_fitting_tilings"][mode])
            counts[mode]+=possible
        counts["mixed_only"]+=mixed and not split
    assert counts["mixed_only"]==result["only_mixed_patterns"]
    lower=service["panels"]["cap/old_late_ceiling/16122/native/1"]["observed_arrival"]
    assert len(lower["actual_passed"])==6 and len(lower["clients"])==7
    assert (window["checks"]["all_due"]["deficit_ns"],window["checks"]["minimal"]["deficit_ns"])==(35469765,996277)
    with output.open("x") as f:
        json.dump(dict(sources={n:digest(base/(n+".json")) for n in ("prices","service","critical","prefix","cutoff","window","rescue")},
                       independent_python_calendars=checks,public_accuracy_patterns=counts,
                       native_six=lower["actual_passed"],all_seven_drained_ns=lower["drain_ns"],
                       scope="Independent two-stream recurrence reprices every tiling and both neighbours at every "
                             "maximum price for a single purchase. Accuracy patterns are enumerated, not sampled."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.base,args.output)
