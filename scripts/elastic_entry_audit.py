"""Independently reprice the constructive delivery and verify the finite interval exclusions."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

from elastic_arrival_envelope import digest,records
from elastic_arrival_schedule import costs,prefill_prices
from elastic_entry_intervals import certificate_check,window_bounds
from elastic_entry_wave import buffered_delivery


def toy():
    cases=edges_checked=0
    for R,n in product((2,3),range(1,5)):
        for delays in product(range(R+1),repeat=n-1):
            d=(*delays,R)
            o=SimpleNamespace(release=0,first_due=1000,gap=1000,depth=R)
            c=[0,11,16]
            lower,upper,_=window_bounds(o,1000,0,d,c)
            start=(0,0,0)
            reached={start:0}
            edges={}
            for work in range(n*R):
                for state,t in list(reached.items()):
                    i,x,y=state
                    if i*R+x+y!=work:
                        continue
                    choices=[]
                    for root,child in ((1,0),(0,1),(1,1)):
                        if child and (i+1>=n or x<d[i] or y+1>x+root):
                            continue
                        X,Y=x+root,y+child
                        nxt=(i,X,Y)
                        if X==R:
                            nxt=(i+2,0,0) if Y==R else (i+1,Y,0)
                        ids=([i] if root else [])+([i+1] if child else [])
                        duration=c[len(ids)]
                        reached[nxt]=min(reached.get(nxt,10**9),t+duration)
                        choices.append((nxt,ids,duration))
                    edges[state]=choices
            tail={(n,0,0):0}
            for state in sorted(edges,key=lambda s:s[0]*R+s[1]+s[2],reverse=True):
                tail[state]=min(k+tail[v] for v,_,k in edges[state])
            for state,options in edges.items():
                for nxt,ids,k in options:
                    for i in ids:
                        assert reached[state]>=lower[i]
                        assert 1000-tail[nxt]<=upper[i+1]
                    edges_checked+=1
            cases+=1
    return dict(cases=cases,checked_transitions=edges_checked)


def replay_copy(record,offers,end,ev,pref,core,head):
    group=[o for o in offers if o.row in record["group"]]
    programs=[]
    source_counts={}
    flexible=[]
    for o in group:
        row=ev[str(o.row)]
        R=o.depth
        begin=[0]
        required=[]
        for i,e in enumerate(row[:-1]):
            delay=0 if e["recent"] else e["shallow"]
            s=max(begin[-1]+delay,begin[-2]+R if len(begin)>1 else 0)
            if s<begin[-1]+e["shallow"]:
                assert e["recent"] and e["recent_id"]==e["actual"]
                required.append(i)
            begin.append(s)
        work,reads,outputs,replaceable=defaultdict(int),defaultdict(int),defaultdict(list),defaultdict(list)
        early_reads=0
        for i,(s,e) in enumerate(zip(begin,row,strict=True)):
            for t in range(s,s+R):
                work[t]+=1
            reads[s+R-1]+=1
            outputs[s+R-1].append(i+1)
            if i+1<len(begin) and not e["recent"] and begin[i+1]<s+R:
                reads[s+e["shallow"]-1]+=1
                early_reads+=1
            if i+1<len(begin) and e["recent"] and s+e["shallow"]<=begin[i+1]<s+R:
                replaceable[s+e["shallow"]-1].append((o.row,i))
                flexible.append((o.row,s+e["shallow"]-1,begin[i+1]))
        source_counts[o.row]=dict(positions=len(row),useful_earlier_than_any_correct_shallow=required,
                                  returned_copy=sum(e["recent_id"] is not None for e in row[:-1]),
                                  correct_copy=sum(e["recent"] for e in row[:-1]),shallow_reads=early_reads,
                                  copies_replaceable_by_an_extra_head=sum(map(len,replaceable.values())))
        programs.append([(work[t],reads[t],outputs[t],replaceable[t]) for t in sorted(work)])
    def reprice(tax,details=False):
        ready=[[] for o in group]
        pos=[-1]*len(group)
        now=group[0].release
        ticks=0
        for action,original in record["witness"]["actions"]:
            if pos[action[0]]<0:
                i,=action
                now=max(now,group[i].release)+pref[group[i].row]
                ready[i].append(now)
            else:
                local=[programs[i][pos[i]] for i in action]
                now+=core[sum(j[0] for j in local)]+head[sum(j[1] for j in local)]+tax
                ticks+=1
                for i,(_,_,out,_) in zip(action,local,strict=True):
                    for index in out:
                        assert len(ready[i])==index
                        ready[i].append(now)
            assert tax or now==original
            for i in action:
                pos[i]+=1
        assert pos==[len(p) for p in programs]
        ok=now<=end
        clients=[]
        for i,(o,r) in enumerate(zip(group,ready,strict=True)):
            release,peak=buffered_delivery(r,o)
            gap=max(b-a for a,b in zip(release,release[1:]))
            ok &= release[0]<=o.first_due and gap<=o.gap
            if not tax:
                stored=record["witness"]["clients"][i]
                assert r==stored["ready"] and release==stored["delivery"] and peak==stored["peak_buffer"]
            clients.append(dict(row=o.row,first_slack_ns=o.first_due-release[0],max_gap_ns=gap,
                                gap_limit_ns=o.gap,peak_buffer=peak))
        return (ok,now,ticks,clients) if details else ok
    good,finish,ticks,clients=reprice(0,True)
    assert good
    # A fixed dispatch sequence has nondecreasing native ready times under a serial tax.
    # The absolute ready-deadline and handback upper uses compulsory native work alone.
    # For the finite-buffer release check below and at the adjacent integer, give a
    # witness and failure; no global optimum over dispatch or other taxes is asserted.
    lo,hi=0,1
    while reprice(hi):
        lo,hi=hi,2*hi
    while hi-lo>1:
        mid=(lo+hi)//2
        if reprice(mid):
            lo=mid
        else:
            hi=mid
    assert reprice(lo) and not reprice(hi)
    # For exactly k extra projections already bought, the earliest device time dominates
    # every later one under absolute native-ready deadlines and the frozen dispatch order.
    # Reconstruct the maximizing path and check its actual bounded-buffer publications.
    pos=[-1]*len(group)
    states={0:group[0].release}
    parents=[]
    trace=[]
    core_at=defaultdict(list)
    base_heads={}
    mandatory=0
    for act,original in record["witness"]["actions"]:
        if pos[act[0]]<0:
            i,=act
            o=group[i]
            slots=[(0,0)]
            release,base,deadline=o.release,pref[o.row],o.first_due
            ids=[]
            emitting=[(i,0)]
            mandatory+=base
        else:
            local=[programs[i][pos[i]] for i in act]
            inputs=sum(x[0] for x in local)
            heads=sum(x[1] for x in local)
            ids=[key for x in local for key in x[3]]
            slots=[(k,head[heads+k]) for k in range(len(ids)+1)]
            emitting=[(i,j) for i,x in zip(act,local,strict=True) for j in x[2]]
            release,base=0,core[inputs]
            deadline=min([end]+[group[i].first_due+j*group[i].gap for i,j in emitting])
            mandatory+=base+head[heads]
            base_heads[len(trace)]=heads
            for i in act:
                core_at[group[i].row].append(len(trace))
        nxt,par={},{}
        for paid,t in states.items():
            for extra,delta in slots:
                done=max(t,release)+base+delta
                if done<=deadline and done<nxt.get(paid+extra,10**20):
                    nxt[paid+extra]=done
                    par[paid+extra]=(paid,extra,done)
        states=nxt
        assert 0 in states and states[0]==original
        parents.append(par)
        trace.append((ids,emitting))
        for i in act:
            pos[i]+=1
    cap=max(states)
    paid=cap
    subset=[]
    clocks=[[] for _ in group]
    for par,(ids,emitting) in zip(reversed(parents),reversed(trace),strict=True):
        paid,k,t=par[paid]
        subset.extend(ids[:k])
        for i,j in reversed(emitting):
            clocks[i].append(t)
    assert paid==0 and len(subset)==cap
    feasible=True
    for o,r in zip(group,clocks,strict=True):
        pub,peak=buffered_delivery(r[::-1],o)
        feasible &= pub[0]<=o.first_due and max(b-a for a,b in zip(pub,pub[1:]))<=o.gap and peak<=32
    early=sum(len(v["useful_earlier_than_any_correct_shallow"]) for v in source_counts.values())
    total=sum(v["copies_replaceable_by_an_extra_head"] for v in source_counts.values())
    extra_set=set(subset)
    # Relax the fixed fallback visit. A delayed projection may share any existing
    # decode read from the earliest matching hidden state through the child's first
    # global tick (inclusive, even if the head would actually be too late). Standalone
    # groups can consume any idle time. Keep the original paid head batches intact.
    eligible=defaultdict(int)
    for rid,first,last in flexible:
        for i in range(core_at[rid][first],core_at[rid][last]+1):
            if i in base_heads:
                eligible[i]+=1
    slack=end-group[0].release-mandatory
    density=min(head[w]//w for w in range(1,len(head)))
    rent=None
    for price in [*range(50000,density+1,1000),density]:
        discount=sum(max(price*k-(head[base_heads[j]+k]-head[base_heads[j]])
                         for k in range(n+1)) for j,n in eligible.items())
        bound=(slack+discount)//price
        if rent is None or bound<rent["max_extra"]:
            rent=dict(max_extra=bound,price_ns=price,discount_ns=discount,total_slack_ns=slack)
    rent["min_supplied_copies"]=early+max(0,total-rent["max_extra"])
    adjustment=dict(fixed_early_entries=early,replaceable_entries=total,max_additional_shallow_reads=cap,
                    minimum_supplied_copies=early+total-cap,achieved_with_buffer32=feasible,
                    flexible_read_time_necessary=rent,
                    supplied_to_save_heads=[key for ids,_ in trace for key in ids if key not in extra_set],
                    paid_extra_inputs=subset,finish_with_max_reads_ns=states[cap],
                    scope="Fixed core dispatch and inputs. Buy one projection at the first correct "
                          "observed shallow visit, or supply the known copy. Other read times are outside this menu.")
    return dict(finish_ns=finish,handback_ns=end,spare_ns=end-finish,ticks=ticks,clients=clients,
                tested_uniform_tick_tax_pass_ns=lo,adjacent_fail_ns=hi,source_counts=source_counts,
                copying_and_reading=adjustment)


def main(args):
    root=args.directory
    data=json.loads((root/"source-bounds.json").read_bytes())
    offers,end,est,core,head=costs()
    proofs=[]
    for name in ("intervals.jsonl","refined-intervals.jsonl","program-bounds.json"):
        items=records(root/name) if name.endswith("jsonl") else json.loads((root/name).read_bytes())["groups"]
        for item in items:
            proof=item["certificate"]
            if proof:
                a,b=certificate_check(item["problem"],core,proof["weights"])
                assert a>b and (a,b)==(Fraction(proof["demand"]),Fraction(proof["supply"]))
                proofs.append(dict(file=name,label=item["label"],source=item.get("source","actual programs"),
                                   group=item.get("group",item.get("rows")),ratio=float(a/b)))
    witnesses=records(root/"buffered-witnesses.jsonl")
    copy,= (x for x in witnesses if x["source"]=="copy_correct" and x["witness"])
    out=dict(price_proofs=proofs,small_graph=toy(),copy_schedule=replay_copy(
             copy,offers,end,data["events"],prefill_prices("paid_guest",est),core,head))
    out["sources"]={p.name:digest(p) for p in sorted(root.iterdir()) if p.suffix in (".json",".jsonl")
                    and p!=args.output and p.name!="audit.json"}
    args.output.write_text(json.dumps(out,indent=2)+"\n")
    print(out["small_graph"],len(proofs),out["copy_schedule"]["tested_uniform_tick_tax_pass_ns"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    main(p.parse_args())
