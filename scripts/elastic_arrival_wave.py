"""Test static multi-position waves on the cohorts still open after the live-window certificate."""

import argparse
from collections import Counter
from dataclasses import dataclass,field
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest, records
from elastic_arrival_schedule import costs,load_refs,prefill_prices,probe_depth
from elastic_copy_frontier import verify_blocks


@dataclass
class Cell:
    token: int
    visits: int = 0
    proposal: int | None = None


@dataclass
class Lane:
    offer: object
    ref: dict
    ready: list
    cells: list
    last_grant: int = -1


def execute(cohort,end,refs,prices,live,probe,extras,layout,poison=-1):
    pref,core,head=prices
    pending=list(reversed(cohort))
    active=[]
    done=[]
    counts=Counter()
    fingerprint=hashlib.sha256()
    now=cohort[0].release
    tick=0
    while active or pending:
        if not active:
            now=max(now,pending[-1].release)
        if pending and pending[-1].release<=now:
            o=pending.pop()
            if not refs[o.row]["complete"]:
                raise ValueError("need full EOS to construct delivery schedule")
            now+=pref[o.row]
            s=Lane(o,refs[o.row],[now],[Cell(refs[o.row]["words"][0])])
            (active if len(s.ref["words"])>1 else done).append(s)
            continue
        def due(s):
            return s.offer.first_due+len(s.ready)*s.offer.gap
        first=min(due(s) for s in active)
        roots=[s for s in active if layout=="all" or due(s)<=first+core[len(active)]]
        work=[(s,0) for s in roots]
        optional=[]
        for s in roots:
            last=s.cells[-1]
            if last.proposal is not None and len(s.cells)<live and len(s.ready)+len(s.cells)<s.offer.cap:
                # Only the terminal read of the true root can stop the stream. Predictions of EOS
                # on a tentative suffix still incur this policy's scheduled work until validation.
                s.cells.append(Cell(last.proposal))
            optional.extend((s,i) for i in range(1,len(s.cells)) if s.cells[i].visits<s.cells[i-1].visits)
        budget,policy=extras
        if policy=="round":
            optional.sort(key=lambda v:(v[1],v[0].last_grant,v[0].offer.row))
        else:
            optional.sort(key=lambda v:(due(v[0]),v[1],v[0].offer.row))
        optional=optional[:budget]
        for s,i in optional:
            s.last_grant=tick
        work+=optional
        projected=[]
        terminal=[]
        for s,i in work:
            cell=s.cells[i]
            cell.visits+=1
            if cell.visits==s.offer.depth:
                if i!=0:
                    raise ValueError("nonroot terminal read")
                terminal.append(s)
            elif (cell.visits==probe_depth(probe,s.offer.depth) and i==len(s.cells)-1
                  and len(s.ready)+i+1<s.offer.cap):
                projected.append((s,i))
        for s,i in projected:
            idx=len(s.ready)-1
            words=s.ref["words"]
            # Only the evaluator selects an observed value for a true causal prefix. The scheduler
            # never branches on a tentative token's identity, correctness, EOS, or score.
            valid=idx+i<len(words)-1 and all(c.token==w for c,w in
                                             zip(s.cells[:i+1],words[idx:idx+i+1],strict=True))
            cell=s.cells[i]
            cell.proposal=s.ref["reads"][idx+i][cell.visits-1] if valid else poison
            counts["unobserved_wrong_prefix_reads"]+=int(not valid)
        now+=core[len(work)]+head[len(projected)+len(terminal)]
        fingerprint.update(str((now,[(s.offer.row,i) for s,i in work],
                                [(s.offer.row,i) for s,i in projected])).encode())
        counts.update(ticks=1,cells=len(work),early_heads=len(projected),terminal_heads=len(terminal))
        for s in terminal:
            gold=s.ref["words"][len(s.ready)]
            if s.cells[0].token!=s.ref["words"][len(s.ready)-1]:
                raise ValueError("committed a path with incorrect input")
            s.ready.append(now)
            s.cells.pop(0)
            if len(s.ready)==len(s.ref["words"]):
                done.append(s)
                active.remove(s)
            elif not s.cells or s.cells[0].token!=gold:
                counts["rolled_back_cells"]+=sum(c.visits for c in s.cells)
                s.cells=[Cell(gold)]
        tick+=1
    violation=max(when-min(end,s.offer.first_due+i*s.offer.gap)
                  for s in done for i,when in enumerate(s.ready))
    return dict(excess_ns=violation,end_ns=now,counts=dict(counts),tick_digest=fingerprint.hexdigest(),
                clients={s.offer.row:len(s.ready) for s in done})


def perfect_blocks(cohort,end,refs,prices,width,first_single,layout,copy_plans=None,one_miss=None,save=False):
    # The oracle supplies the exact future inputs at admission, including EOS. Consecutive slots
    # in one block share a KV row and are verified together by R full causal passes and all heads.
    pref,core,head=prices
    pending=list(reversed(cohort))
    active=[]
    done=[]
    now=cohort[0].release
    ticks=0
    events=[]
    while active or pending:
        if not active:
            now=max(now,pending[-1].release)
        if pending and pending[-1].release<=now:
            o=pending.pop()
            now+=pref[o.row]
            active.append(dict(offer=o,ready=[now],block=0,visit=0,rounds=0))
            if save:
                events.append(("prefill",o.row))
            continue
        limits=[]
        for s in active:
            o=s["offer"]
            if not s["block"]:
                n=len(refs[o.row]["words"])-len(s["ready"])
                s["block"]=min(n,1 if first_single and len(s["ready"])==1 else width)
                assert n>0 and refs[o.row]["complete"]
                if copy_plans and o.row in copy_plans:
                    s["block"]=copy_plans[o.row][s["rounds"]][0]
            earliest=o.first_due+len(s["ready"])*o.gap
            if layout=="slack":
                earliest-=(o.depth-s["visit"])*core[s["block"]]+head[s["block"]]
            limits.append(earliest)
        full=sum(s["block"] for s in active)
        chosen=[s for s,t in zip(active,limits,strict=True) if layout=="all" or t<=min(limits)+core[full]]
        starts=sum(s["block"]-1 for s in chosen if s["visit"]==0)
        for s in chosen:
            s["visit"]+=1
        final=[s for s in chosen if s["visit"]==s["offer"].depth]
        duration=core[sum(s["block"] for s in chosen)]+head[sum(s["block"] for s in final)]
        now+=duration
        issued=[]
        for s in final:
            rid=s["offer"].row
            committed=(copy_plans[rid][s["rounds"]][1] if copy_plans and rid in copy_plans else s["block"])
            if one_miss==(rid,len(s["ready"])) and s["block"]==2:
                committed=1
            s["ready"].extend([now]*committed)
            issued.append((rid,committed))
            s["rounds"]+=1
            s["visit"]=s["block"]=0
            if len(s["ready"])==len(refs[s["offer"].row]["words"]):
                active.remove(s)
                done.append(s)
        if save:
            events.append(("core",duration,starts,issued))
        ticks+=1
    excess=max(t-min(end,s["offer"].first_due+i*s["offer"].gap) for s in done for i,t in enumerate(s["ready"]))
    res=dict(excess_ns=excess,end_ns=now,ticks=ticks)
    if save:
        res["events"]=events
    return res


def oracle_tolerance(cohort,end,refs,prices,best):
    from elastic_arrival_audit import test_budget
    pref=prices[0]
    byrow={o.row:o for o in cohort}
    issued=perfect_blocks(cohort,end,refs,prices,2,False,best["layout"],save=True)["events"]
    def charge(tax,per_proposal):
        now=cohort[0].release
        ready={}
        for event in issued:
            if event[0]=="prefill":
                rid=event[1]
                now=max(now,byrow[rid].release)+pref[rid]
                ready[rid]=[now]
            else:
                _,duration,starts,commits=event
                now+=duration+tax*(starts if per_proposal else int(starts>0))
                for rid,n in commits:
                    ready[rid].extend([now]*n)
        defect,rid,i=max((t-min(end,byrow[rid].first_due+i*byrow[rid].gap),rid,i)
                         for rid,ts in ready.items() for i,t in enumerate(ts))
        return defect,rid,i,ready
    misses={}
    for o in cohort:
        # For two correct positions per block, its first native successor is the only prompt-free guess.
        events=[]
        for i in range(1,len(refs[o.row]["words"])-1,2):
            failed=perfect_blocks(cohort,end,refs,prices,2,False,best["layout"],one_miss=(o.row,i))
            events.append([i,failed["excess_ns"]])
        misses[o.row]=dict(tested=len(events),breaks=sum(ns>0 for _,ns in events),output_index_and_excess_ns=events)
    return dict(single_errors=misses,
                extra_per_proposal=test_budget(lambda x:charge(x,True)),
                extra_per_tick_with_new_proposals=test_budget(lambda x:charge(x,False)))


def copy_substitutions(offers,end,refs,prices,perfect,tokens,eos):
    out=[]
    for record in perfect:
        ids=record["rows"]
        cohort=[o for o in offers if o.row in ids]
        plans={o.row:verify_blocks(tokens[str(o.row)]["ouro"],refs[o.row]["words"],o.cap,1,eos) for o in cohort}
        details=[]
        for size in range(len(ids)+1):
            for given in combinations(ids,size):
                other={rid:v for rid,v in plans.items() if rid not in given}
                clocks=[dict(layout=layout,**perfect_blocks(cohort,end,refs,prices,2,False,layout,other))
                        for layout in ("all","urgent","slack")]
                details.append(dict(given=given,best=min(clocks,key=lambda r:(r["excess_ns"],r["end_ns"]))))
        copies={rid:dict(offered=sum(w-1 for w,n in v),accepted=sum(n-1 for w,n in v)) for rid,v in plans.items()}
        passing=[r for r in details if r["best"]["excess_ns"]<=0]
        minimum=min((len(r["given"]) for r in passing),default=None)
        sensitivity=(oracle_tolerance(cohort,end,refs,prices,record["best"]) if record["best"]["excess_ns"]<=0 else None)
        out.append(dict(rows=ids,copy=copies,minimum_given_in_tested_schedules=minimum,oracle_tolerance=sensitivity,
                        minimal_gifts=[r for r in passing if len(r["given"])==minimum],substitutions=details))
    return out


def main(args):
    offers,end,estimates,core,head=costs()
    source=json.loads(args.dual.read_bytes())
    refs=load_refs(args.logs)
    out={}
    perfect={}
    for label in ("free","dev","paid_guest"):
        prices=prefill_prices(label,estimates),core,head
        out[label]={}
        for live in (3,4):
            gate=source["panels"][label][f"live_shallow_{live}"]
            candidates=[]
            for group in gate["maximum_candidate_sets"]:
                cohort=[o for o in offers if o.row in group]
                trials=[]
                for probe,extra,layout in product((1,2,3,"half","late"),
                                                  ((64,"deadline"),(1,"round"),(2,"round"),(2,"deadline")),
                                                  ("all","urgent")):
                    r=execute(cohort,end,refs,prices,live,probe,extra,layout)
                    trials.append(dict(probe=probe,extra=extra,layout=layout,**r))
                best=min(trials,key=lambda r:(r["excess_ns"],r["end_ns"]))
                # Substitute a different value even when it could equal a real token. All cohort
                # dispatches, admissions to the next depth and full-depth receipts must be identical.
                alt=execute(cohort,end,refs,prices,live,best["probe"],best["extra"],best["layout"],poison=198)
                if alt["tick_digest"]!=best["tick_digest"]:
                    raise ValueError("scheduling observed the value of an unavailable wrong-branch logit")
                candidates.append(dict(rows=group,passing=sum(r["excess_ns"]<=0 for r in trials),
                                       trials=len(trials),best=best))
            out[label][live]=candidates
            print(label,live,len(candidates),sum(r["passing"]>0 for r in candidates),
                  min(r["best"]["excess_ns"] for r in candidates),flush=True)
        perfect[label]={}
        for live in (2,4):
            key="live_given_2" if live==2 else "given_4"
            groups=[]
            for ids in source["panels"][label][key]["maximum_candidate_sets"]:
                cohort=[o for o in offers if o.row in ids]
                trials=[dict(width=w,small_first=small,layout=layout,
                             **perfect_blocks(cohort,end,refs,prices,w,small,layout))
                        for w,small,layout in product(range(2,live+1),(False,True),("all","urgent","slack"))]
                best=min(trials,key=lambda r:(r["excess_ns"],r["end_ns"]))
                groups.append(dict(rows=ids,best=best,passing=sum(r["excess_ns"]<=0 for r in trials)))
            perfect[label][live]=groups
    eos_source=Path("evidence/210/hold-b2.jsonl")
    eos=set(next(r["eos"] for r in records(eos_source) if r["kind"]=="reference"))
    if digest(args.tokens)!=json.loads(MANIFEST.read_bytes())["token_cache_sha256"]:
        raise ValueError("changed prompt tokens for context copy")
    hybrids=copy_substitutions(offers,end,refs,(prefill_prices("dev",estimates),core,head),perfect["dev"][2],
                               json.loads(args.tokens.read_bytes()),eos)
    args.output.write_text(json.dumps(dict(sources={str(p):digest(p) for p in [args.dual,args.tokens,eos_source,*args.logs]},
                      panels=out,perfect_blocks=perfect,dev_copy_substitutions=hybrids,
                      scope="Only maximum cohorts left open by each priced bound. "
                      "one fixed shallow probe, width-only native prices, greedy or request-position sampling draws. "
                      "Wrong-branch proposals only affect work later discarded. Proposal identity never changes "
                      "dispatch. These schedules have not been timed or audited on mixed-depth hardware."),
                      indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("dual",type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    p.add_argument("--tokens",type=Path,default=Path("scratch/207-inputs/request-token-ids.json"))
    main(p.parse_args())
