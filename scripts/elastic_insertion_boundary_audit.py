"""Verify the latest ordinary intervention from primitive native work and a direct first-token inequality."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_clock import Panel, inputs
from elastic_insertion_reorder import contracts
from elastic_whole_audit import public_clock


def check_sends(ready, fixed, boundary, first_due, gap, endpoints):
    # Project the difference constraints on one token at a time, then recover a full bounded publication.
    bounds=[]
    for i,t in enumerate(ready):
        lo=max(t,boundary) if i>=len(fixed) else max(t,fixed[i])
        hi=ready[min(len(ready)-1,i+31)]
        if i<len(fixed):
            hi=min(hi,fixed[i])
        if i in endpoints:
            lo,hi=max(lo,endpoints[i]),min(hi,endpoints[i])
        if bounds:
            lo,hi=max(lo,bounds[-1][0]),min(hi,bounds[-1][1]+gap)
        else:
            hi=min(hi,first_due)
        assert lo<=hi
        bounds.append((lo,hi))
    sent=[bounds[-1][1]]
    for lo,hi in reversed(bounds[:-1]):
        choice=min(hi,sent[-1])
        assert max(lo,sent[-1]-gap)<=choice
        sent.append(choice)
    sent.reverse()
    assert sent[:len(fixed)]==fixed
    assert all(a<=b for a,b in zip(ready,sent)) and all(a<=b for a,b in zip(sent,ready[31:]))
    return sent


def main(base,output):
    p=Panel("q3/history",inputs())
    notice=json.loads((base/"notice.json").read_bytes())
    guest=notice["guest"]
    donor=16110
    with gzip.open(base/"notice-actions.jsonl.gz","rt") as f:
        split, choices, suffix=json.loads(next(f))
        assert next(f,None) is None
    prior=[]
    lane=[]
    for kind,s,e,rows in p.rec["actions"]:
        if kind=="prefill":
            primitive=[(s,e,(rows,),True)]
        else:
            price=p.core[len(rows)]
            primitive=[(s+i*price,e if i==3 else s+(i+1)*price,tuple(rows),False) for i in range(4)]
        for item in primitive:
            t,end,members,first=item
            others=tuple(r for r in members if r!=donor)
            if others:
                lane.append((others,first))
            prior.append(item)
    sizes={r:p.by[r].cap for r in p.admitted}|{guest:len(p.refs[guest]["words"])}
    by=contracts(p,True)
    seq=[lane]
    for r in (donor,guest):
        seq.append([((r,),True)]+[((r,),False)]*((sizes[r]-1)*p.by[r].depth))
    before=Counter()
    for _,_,rows,_ in prior[:split]:
        before[0]+=any(r!=donor for r in rows)
        before[1]+=donor in rows
    work=prior[:split].copy()
    pos=[before[0],before[1],0]
    for mask,end in zip(choices,suffix,strict=True):
        ops=[]
        for i,ss in enumerate(seq):
            if mask & (1<<i):
                ops.append(ss[pos[i]])
                pos[i]+=1
        firsts=[o for o in ops if o[1]]
        assert not firsts or len(ops)==1
        work.append((None,end,tuple(r for rows,_ in ops for r in rows),bool(firsts)))
    assert pos==list(map(len,seq))
    limits={}
    for r in p.admitted:
        fixed,_=public_clock(p.by[r],[p.beats[i].end for i in p.words[r]])
        limits[r]=[t for t in fixed if t<=prior[split-1][1]]
    visits=Counter()
    ready=defaultdict(list)
    previous=0
    for start,end,rows,first in work:
        assert rows and len(rows)==len(set(rows))
        if first:
            r,=rows
            cost=p.pref[r]
            assert not ready[r] and end-cost>=p.by[r].release
            ready[r].append(end)
        else:
            heads=0
            for r in rows:
                assert ready[r]
                visits[r]+=1
                if visits[r]%p.by[r].depth==0:
                    heads+=1
                    ready[r].append(end)
            cost=p.core[len(rows)]+p.head[heads]
        assert end-cost>=previous and (start is None or start==end-cost)
        previous=end
    observed={}
    for r,times in ready.items():
        rec=notice["full_contract"]["clients"][str(r)]
        assert len(times)==sizes[r]==rec["words"] and rec["max_gap_ns"]<=by[r].gap
        sent=check_sends(times,limits.get(r,[]),prior[split-1][1],by[r].first_due,rec["max_gap_ns"],
                         {0:rec["first_ns"],len(times)-1:rec["last_ns"]})
        passed=sent[0]<=p.by[r].first_due and max((b-a for a,b in zip(sent,sent[1:])),default=0)<=p.by[r].gap
        assert passed==rec["passed"]
        observed[r]=passed
    assert set(ready)==set(sizes)
    latest=p.by[guest].first_due-p.pref[guest]
    at,beyond=prior[split-1][1],prior[split][1]
    assert notice["longest_possible_cut"]==notice["longest_certified_cut"]==split and at<=latest<beyond
    assert notice["release_ns"]<at and notice["first_excluded_cut"]==split+1
    seventh={}
    for k,v in json.loads((base/"seventh.json").read_bytes())["panels"].items():
        quotes=v["quotes"]
        valid=[(q["price_ns"]-q["max_fluid_ns"],int(row),q["max_fluid_ns"],q["price_ns"])
               for row,q in quotes.items() if q["max_fluid_ns"] is not None]
        shortfall,closest,available,needed=min(valid)
        assert len(quotes)==41 and shortfall>0 and not v["complete"]
        seventh[k]=dict(candidates=len(quotes),min_shortfall_ns=shortfall,closest=closest,
                        available_ns=available,price_ns=needed)
    with output.open("x") as f:
        json.dump(dict(sources={k:digest(base/k) for k in ("notice.json","seventh.json")},
                       paid_ticks=len(work),protected=sorted(r for r in observed if observed[r]),
                       cutoff_ns=at,guest_release_ns=p.by[guest].release,last_legal_prefill_start_ns=latest,
                       next_original_end_ns=beyond,next_first_miss_ns=beyond-latest,
                       decision_after_arrival_ns=at-p.by[guest].release,room_at_last_boundary_ns=latest-at,
                       pinned_publications={r:len(ts) for r,ts in limits.items()},seventh=seventh),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.base,args.output)
