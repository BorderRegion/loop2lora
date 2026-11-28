"""Keep the actual dispatch and publication prefix, then try admitting the sixth customer on arrival."""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import replace
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_align import retime
from elastic_insertion_audit import Backward
from elastic_insertion_clock import Panel, inputs
from elastic_insertion_donor import DONOR, GUEST, align, programs, timeline_for
from elastic_insertion_relax import one_loop
from elastic_whole_audit import public_clock
from elastic_whole_inputs import event_writer


def old_prefix(panel):
    seq, ctr, sizes = programs(panel,"cap","fair","native")
    beats = one_loop(panel).beats
    left, middle, _ = seq
    count = [[0,0]]
    original = []
    for b in beats:
        i,j = count[-1]
        work=[]
        if any(r!=DONOR for r in b.rows):
            work.append(left[i])
            i+=1
        if DONOR in b.rows:
            work.append(middle[j])
            j+=1
        assert {r for op in work for r in op.members}==set(b.rows)
        assert {r for op in work for r in op.output}==set(b.emitted)
        ns = panel.pref[b.rows[0]] if b.kind=="prefill" else panel.core[len(b.rows)]+panel.head[len(b.emitted)]
        assert ns==b.end-b.begin
        original.append((ns,b.release,b.emitted))
        count.append([i,j])
    assert count[-1]==[len(left),len(middle)]
    sent={}
    for r in panel.admitted:
        ts=[b.end for b in beats if r in b.emitted]
        sent[r],_=public_clock(panel.by[r],ts)
    return seq,ctr,sizes,beats,count,original,sent


def remaining(seq, ctr, count, sent, observations, boundary):
    # An already published token can only move a later deadline forward.
    future=[]
    for s,n in zip(seq,(*count,0),strict=True):
        ordinals=Counter(r for op in s[:n] for r in op.output)
        part=[]
        for op in s[n:]:
            due=op.latest
            for r in op.output:
                ordinals[r]+=1
                paid=sent.get(r,[])
                if r in ctr and paid:
                    due=min(due,paid[-1]+(ordinals[r]-len(paid))*ctr[r].gap)
            part.append(replace(op,latest=due))
        if part:
            part[0]=replace(part[0],release=max(part[0].release,boundary))
        future.append(part)
    assert all(len(sent.get(r,()))<=n for r,n in observations.items())
    return future


def publish_after(o, initial_ready, already_sent, new_ready, boundary):
    q=deque(initial_ready[len(already_sent):])
    emitted=list(already_sent)
    peak=len(q)
    due=emitted[-1]+o.gap if emitted else o.first_due

    def publish(t):
        nonlocal due
        assert q.popleft()<=t and t>=boundary and (not emitted or t>=emitted[-1])
        emitted.append(t)
        due=t+o.gap

    for t in new_ready:
        while q and due<=t:
            publish(due)
        q.append(t)
        peak=max(peak,len(q))
        if t>=due or len(q)==32:
            publish(t)
    while q:
        publish(new_ready[-1] if new_ready else boundary)
    assert len(emitted)==len(initial_ready)+len(new_ready) and peak<=32
    return emitted


def main(base,forward,reverse,output):
    p=Panel("q3/history",inputs())
    seq,ctr,sizes,beats,counts,prior,original_sent=old_prefix(p)
    backwards=Backward(reverse,p)
    arrival=p.by[GUEST].release
    at_arrival=next(i+1 for i,b in enumerate(beats) if b.begin<=arrival<b.end)
    cache={}

    def trial(cut):
        if cut in cache:
            return cache[cut]
        end=beats[cut-1].end if cut else 0
        boundary=max(end,arrival) if cut==at_arrival else end
        sent={r:[t for t in ts if t<=boundary] for r,ts in original_sent.items()}
        old_ready=defaultdict(list)
        for b in beats[:cut]:
            for r in b.emitted:
                old_ready[r].append(b.end)
        future=remaining(seq,ctr,counts[cut],sent,{r:len(v) for r,v in old_ready.items()},boundary)
        latest=backwards.latest(future,1)
        record=dict(cut=cut,boundary_ns=boundary,next_old_issue_ns=beats[cut].begin if cut<len(beats) else None,
                    latest_relaxed_start_ns=latest,can_start=latest>=boundary,
                    published_before={r:len(v) for r,v in sent.items()})
        cache[cut]=(record,future,sent,old_ready)
        return cache[cut]

    # Reproducing an additional original issue restricts the path. Check the two neighbouring decisions.
    assert trial(0)[0]["can_start"]
    if trial(at_arrival)[0]["can_start"]:
        lo,hi=at_arrival,len(beats)
    else:
        lo,hi=0,at_arrival
    assert not trial(hi)[0]["can_start"]
    while hi-lo>1:
        mid=(hi+lo)//2
        if trial(mid)[0]["can_start"]:
            lo=mid
        else:
            hi=mid

    def witness(cut):
        case,future,sent,old=trial(cut)
        boundary=case["boundary_ns"]
        path=align(forward,future,p,1)
        if path is None:
            return None
        tail,_=timeline_for(future,path,p,1)
        clock=retime(prior[:cut]+tail,ctr,prefix_ends=[b.end for b in beats[:cut]],sent_before=sent,boundary=boundary)
        if clock is None:
            return None
        new=defaultdict(list)
        for (_,_,rs),t in zip(tail,clock[cut:],strict=True):
            for r in rs:
                new[r].append(t)
        actual={}
        for r in sizes:
            pub=publish_after(ctr.get(r,p.by[r]),old[r],sent.get(r,()),new[r],boundary)
            gap=max((y-x for x,y in zip(pub,pub[1:])),default=0)
            assert len(pub)==sizes[r] and pub[0]<=ctr[r].first_due and gap<=ctr[r].gap
            actual[r]=dict(first_ns=pub[0],last_ns=pub[-1],max_gap_ns=gap,words=len(pub),
                           passed=pub[0]<=p.by[r].first_due and gap<=p.by[r].gap)
        return dict(cut=cut,old_prefix_end_ns=boundary,clients=actual,drain_ns=clock[-1]),path,clock[cut:]

    best=None
    for cut in range(lo,-1,-1):
        best=witness(cut)
        if best:
            break
    assert best is not None
    result,path,clock=best
    with event_writer(output.with_name("notice-actions.jsonl.gz")) as log:
        log.write(json.dumps([result["cut"],path,clock],separators=(",",":"))+"\n")
    passed_at_arrival=result["cut"]>=at_arrival
    data=dict(source=digest(base/"donor.json"),guest=GUEST,release_ns=arrival,arrival_cut=at_arrival,
              arrival_beat=[beats[at_arrival-1].begin,beats[at_arrival-1].end],
              longest_possible_cut=lo,first_excluded_cut=hi,longest_certified_cut=result["cut"],
              usable_after_observation=passed_at_arrival,
              mandatory_notice_ns=max(0,arrival-beats[lo].begin),
              achieved_notice_ns=max(0,arrival-beats[result["cut"]].begin),
              tests=[cache[k][0] for k in sorted(cache)],full_contract=result,
              scope="The prior is E223's padded native dispatch and actual bounded publication times. Only the remaining three local programs can be interleaved. The new request has its archived two-token EOS. Membership and tariffs of future arrivals are still known offline.")
    with output.open("x") as f:
        json.dump(data,f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("base","forward","reverse","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.base,args.forward,args.reverse,args.output)
