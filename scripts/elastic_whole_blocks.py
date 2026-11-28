"""Same-drafter causal dispatch and ordinary, arrival-order off-line completion witnesses."""
import argparse
from functools import cache
import json
from pathlib import Path

from elastic_arrival_schedule import RULE
from elastic_entry_wave import buffered_delivery
from elastic_flood_service import matched
from elastic_source_program import fee, solo
from elastic_source_service import factory, run
from elastic_whole_inputs import data, event_writer, full_window, outcome, prices


def isolated(offers, sizes, pref, refs, tapes, core, head, profiles, public):
    """Subset DP in original arrival order. Only an actually replayed passing client is added."""
    plans = factory(offers, refs, tapes, {}, core, head, profiles, "2048_tail")

    @cache
    def choices(o):
        n = sizes[o.row]-1
        natives = [0]+[j*(o.depth*core[1]+head[1]) for j in range(1,n+1)]
        yieldable = [("native", natives, [])]
        if public and o.row in tapes:
            ref, tape = refs[o.row], tapes[o.row]
            for mode in ("mask","mask_pause"):
                offsets, t = [0], 0
                for op in plans(o.row,mode):
                    t += solo(op,core,head,profiles,"2048_tail")
                    offsets.extend([t]*op.emitted)
                assert len(offsets) == n+1
                yieldable.append((mode,offsets,[]))
            # Cost-minimal purchased blocks, granting first-error information. Charge each full proposal.
            best, block = [0]*(n+1), [1]*n
            for i in reversed(range(n)):
                hi=min(n-i,1+matched(tape[i][0],ref["words"][i+1:]))
                charge=fee(profiles,[o.prompt+i],"2048_tail")+head[13]
                best[i],block[i]=min((best[i+k]+o.depth*core[k]+head[k]+(charge if k>1 else 0),k)
                                     for k in range(1,hi+1))
            i=t=0
            offsets, selected=[0],[]
            while i<n:
                k=block[i]
                t+=best[i]-best[i+k]
                offsets.extend([t]*k)
                selected.append(k)
                i+=k
            yieldable.append(("first_error",offsets,selected))
        return yieldable

    # Earliest finish with a given cardinality. A timestamp can always be retained as idle time.
    states={0:(0,())}
    for o in offers:
        updated=states.copy()
        for number,(now,path) in states.items():
            begin=max(now,o.release)
            first=begin+pref[o.row]
            if first>o.first_due:
                continue
            for mode, offsets, blocks in choices(o):
                ready=[first+t for t in offsets]
                sent,peak=buffered_delivery(ready,o)
                gap=max((b-a for a,b in zip(sent,sent[1:])),default=0)
                if sent[0]>o.first_due or gap>o.gap:
                    continue
                finish=ready[-1]
                if number+1 not in updated or finish<updated[number+1][0]:
                    client=dict(row=o.row,mode=mode,begin=begin,first=sent[0],last=sent[-1],
                                max_gap=gap,peak=peak,words=len(sent),blocks=blocks)
                    updated[number+1]=finish,path+(client,)
        states=updated
    result=states[max(states)]
    return dict(count=max(states),clients=result[1],end=result[0])


def main(output):
    refs,tapes,core,head,profiles,observed,sources=data()
    cutoff=json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    panels,ordered={},{}
    with event_writer(output.with_name(output.stem+"-actions.jsonl.gz")) as log:
        for q in (2,3):
            for scale in (1,20):
                fs=full_window(q,scale)
                for mask,os in (("all",fs),("known",[o for o in fs if o.row in tapes])):
                    end=max(o.first_due+(o.cap-1)*o.gap for o in os)
                    estimate={o.row:(o.estimate,o.announced_work) for o in os}
                    for price in ("dev","paid"):
                        pref=prices(os,observed,price)
                        for world in (("earliest","cap") if mask=="all" else ("cap",)):
                            name=f"q{q}/x{scale}/{mask}/{price}/{world}"
                            sizes={o.row:outcome(o,refs,world) for o in os}
                            ordered[name]={m:isolated(os,sizes,pref,refs,tapes,core,head,profiles,m=="published")
                                           for m in ("native","published")}
                        if mask!="known":
                            continue
                        name=f"q{q}/x{scale}/known/{price}"
                        arms={}
                        plans=factory(os,refs,tapes,{},core,head,profiles,"2048_tail")
                        for mode in ("native","mask","mask_pause","binary1","binary2"):
                            for backend in ("split","mix","uniform_split","uniform_mix"):
                                if backend.startswith("uniform") and mode not in ("mask","mask_pause"):
                                    continue
                                record=run(os,end,estimate,pref,cutoff,refs,plans,mode,backend,False,
                                           core,head,profiles,"2048_tail",False)
                                actions=record.pop("actions")
                                ticks=[a for a in actions if a[0]=="tick"]
                                joint=sum(any(e[1]=="draft" for e in a[3]) and any(e[1]!="draft" for e in a[3])
                                          for a in ticks)
                                arm=f"{mode}/{backend}"
                                arms[arm]=record|dict(ticks=len(ticks),joint=joint)
                                if mode in ("mask","mask_pause") and backend in ("split","mix"):
                                    log.write(json.dumps([name,arm,actions],separators=(",",":"))+"\n")
                        panels[name]=arms
    with output.open("x") as f:
        json.dump(dict(online=panels,ordered=ordered,sources=sources,
                       scope="Online same-source comparisons only on jobs with complete tapes. Ordered native and "
                             "published witnesses know future jobs and their terminal lengths; the latter may buy "
                             "a proposal with the first error known. Unknown tapes get only ordinary native service "
                             "in constructive witnesses. Each paid prefill and verification is disjoint in these witnesses."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
