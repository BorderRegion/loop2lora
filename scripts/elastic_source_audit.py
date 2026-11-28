"""Independently check local ancestries, client clocks and the capacity proofs by Cartesian enumeration."""

import argparse
from collections import Counter, deque
from fractions import Fraction
from functools import cache
from itertools import combinations, product
import json
from math import prod
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest, records
from elastic_arrival_schedule import run as original_half
from elastic_last_visit import causal as original_mask
from elastic_role_audit import certificate
from elastic_role_clock import PPM, feasible
from elastic_source_bound import DRAFT, HEAD_UNIT, NS
from elastic_source_information import GROUP, scenarios, setup
from elastic_source_program import MODES, compile_program, data, fee, solo
from elastic_source_service import factory
from elastic_source_tolerance import build


def ancestry(trace,ref,tape,old):
    words=ref["words"]
    depth=ref["depth"]
    i=level=shadow=0
    pred=paid=w=None
    for a in trace:
        assert a.index==i and i+1<len(words)
        if a.kind=="draft":
            assert level==shadow==0 and paid is None and a.width==a.heads==13 and not a.emitted
            assert a.history==ref["prompt_length"]+i
            paid=tape[i][0]
            continue
        level+=1
        assert level==a.level
        final=level==depth
        if a.kind=="block":
            assert 1<=a.width<=(13 if w is None else w) and (a.width==1 or paid is not None)
            w=a.width
            assert not a.read and not a.read_child and a.child==0 and a.heads==(w if final else 0)
            if not final:
                assert not a.emitted
                continue
            count=1
            for proposed,gold in zip((paid or [])[:w-1],words[i+1:-1]):
                if proposed!=gold:
                    break
                count+=1
            assert a.emitted==count
            i+=count
            level=0
            paid=w=pred=None
            continue
        assert a.kind=="wave" and paid is None
        advanced=a.child>shadow
        assert a.child==shadow+int(advanced) and a.width==1+int(advanced)
        if advanced:
            assert pred is not None and shadow<level-1
        shadow=a.child
        assert a.heads==int(final)+a.read+a.read_child and a.emitted==int(final)
        if a.read:
            assert level==depth//2
            pred=old["reads"][i][level-1]
        if a.read_child:
            assert final and shadow==depth//2 and advanced
        if final:
            keep=pred==words[i+1] and i+2<len(words)
            level=shadow if keep else 0
            i+=1
            pred=old["reads"][i][depth//2-1] if a.read_child and keep else None
            shadow=0
    assert i==len(words)-1


def deliver(ready,o):
    due=o.first_due
    queue=deque()
    sent=[]
    peak=0
    def send(t):
        nonlocal due
        assert queue.popleft()<=t
        sent.append(t)
        due=t+o.gap
    for t in ready:
        while queue and due<=t:
            send(due)
        queue.append(t)
        peak=max(peak,len(queue))
        if t>=due or len(queue)==32:
            send(t)
    while queue:
        send(ready[-1])
    return sent,peak


def local(o,trace,pref,end,core,head,profiles,band):
    ops=[(HEAD_UNIT,pref,pref,1)]
    for a in trace:
        k=DRAFT if a.kind=="draft" else a.width
        d=fee(profiles,[a.history],band) if k==DRAFT else core[k]
        ops.append((k,d,head[a.heads],a.emitted))
    constraints=[]
    completed=0
    for _,_,_,out in ops:
        constraints.append(o.first_due+completed*o.gap)
        completed+=out
    cursor=end
    latest=[]
    for (k,d,h,_),due in zip(reversed(ops),reversed(constraints),strict=True):
        finish=min(cursor,due)
        latest.append(finish)
        cursor=finish-(d if k==HEAD_UNIT else d+h)
    latest.reverse()
    floor=min(h//w for w,h in enumerate(head) if w)
    ranges=[]
    earliest=o.release
    for (k,d,h,_),lf,a in zip(ops,latest,[None,*trace],strict=True):
        if k==HEAD_UNIT:
            ranges.append((k,d,earliest,lf))
            earliest+=d
        else:
            ranges.append((k,1,earliest,lf-h))
            if h:
                ranges.append((HEAD_UNIT,a.heads*floor,earliest+d,lf))
            earliest+=d+h
    return cursor,ranges


def inventory(group,by,pref,end,plans,choices,core,head,profiles,band):
    classes,tiers,alternatives=[],[],[]
    for rid in group:
        o=by[rid]
        alts={}
        codes={0}
        tier=2
        for m in choices[rid]:
            trace=plans(rid,m)
            if not trace:
                continue
            latest,terms=local(o,trace,pref[rid],end,core,head,profiles,band)
            if latest<o.release:
                continue
            alts[m]=terms
            codes.update(k for k,_,_,_ in terms if k!=HEAD_UNIT)
            for a in trace:
                if a.kind=="draft":
                    x=min(a.history,2048) if band=="2048_tail" else a.history
                    tier=min(tier,0 if band=="flat" or x<=128 or x>2048 else 1 if x<=512 else 2)
        assert alts
        alternatives.append(alts)
        tiers.append(tier)
        classes.append(sorted(codes))
    return classes,tiers,alternatives


def check_dual(group,by,refs,pref,end,plans,choices,core,head,profiles,band,backend,cert,cuts=None):
    classes,tiers,al=inventory(group,by,pref,end,plans,choices,core,head,profiles,band)
    n=len(group)
    bounds=[(o.release,o.release+pref[o.row],o.first_due,min(end,o.first_due+(len(refs[o.row]["words"])-1)*o.gap))
            for o in (by[r] for r in group)]
    fine=cuts is not None
    if cuts is None:
        cuts=sorted({t for b in bounds for t in b})
    wage=cert["weights"] if fine else [cert["weights"]]*(len(cuts)-1)
    assert len(wage)==len(cuts)-1 and all(0<=v<2**55 for ws in wage for w in ws for v in w)
    demand=Fraction(0)
    for i,options in enumerate(al):
        alternatives=[]
        for terms in options.values():
            total=Fraction(0)
            for k,count,es,lf in terms:
                if fine:
                    rate=min(wage[e][i][k] for e,(a,b) in enumerate(zip(cuts,cuts[1:])) if es<b and a<lf)
                else:
                    rate=wage[0][i][k]
                total+=Fraction(count*rate,NS if k==HEAD_UNIT else 1)
            alternatives.append(total)
        demand+=min(alternatives)
    @cache
    def patterns(active):
        patterns=[]
        costs=[]
        for ops in product(*(classes[i] if i in active else [0] for i in range(n))):
            draft=[i for i,k in enumerate(ops) if k==DRAFT]
            width=sum(k for k in ops if k!=DRAFT)
            if not any(ops) or width+13*len(draft)>64 or backend=="split" and draft and width:
                continue
            price=profiles["fastest"][len(draft)]
            if draft:
                tier=max(tiers[i] for i in draft)
                price=max(price,profiles[("fastest","512","2048")[tier]][1])
            patterns.append(ops)
            costs.append(max(price,core[width]))
        return np.asarray(patterns,dtype=np.int64),np.asarray(costs,dtype=np.int64)
    supply=Fraction(0)
    for e,(a,b) in enumerate(zip(cuts,cuts[1:])):
        active=tuple(i for i,(_,begin,_,last) in enumerate(bounds) if begin<=a<b<=last)
        allowed={i for i,(release,_,first,_) in enumerate(bounds) if release<=a<b<=first}|set(active)
        rate=Fraction(max((wage[e][i][HEAD_UNIT] for i in allowed),default=0),NS)
        if active:
            ops,t=patterns(active)
            weights=np.asarray(wage[e],dtype=np.int64)
            scores=sum(weights[i][ops[:,i]] for i in active)
            j=int(np.argmax(scores/t))
            num,den=int(scores[j]),int(t[j])
            assert all(int(x)*den<=num*int(y) for x,y in zip(scores,t,strict=True))
            rate=max(rate,Fraction(num,den))
        supply+=(b-a)*rate
    assert demand==Fraction(cert["demand"]) and supply==Fraction(cert["supply"]) and demand>supply
    return float(demand/supply)


def action_replay(trace,offers,refs,pref,end,plans,mode,backend,core,head,profiles,band,clients):
    by={o.row:o for o in offers}
    ready,ipos={},Counter()
    last=0
    for event in trace:
        if event[0]=="prefill":
            _,r,begin,finish=event
            assert last<=begin and begin>=by[r].release and finish-begin==pref[r]
            ready[r]=[finish]
        else:
            _,begin,finish,work=event
            assert last<=begin and len({op[0] for op in work})==len(work)
            d,width,h=[],0,0
            for r,kind,w,heads,hist,index,level,child,read,read_child,emitted in work:
                a=plans(r,mode)[ipos[r]]
                assert (kind,w,heads,hist,index,level,child,read,read_child,emitted)==(
                    a.kind,a.width,a.heads,a.history,a.index,a.level,a.child,a.read,a.read_child,a.emitted)
                assert index==len(ready[r])-1
                ipos[r]+=1
                ready[r].extend([finish]*emitted)
                h+=heads
                if kind=="draft":
                    d.append(hist)
                else:
                    width+=w
            assert not (backend=="split" and d and width)
            assert width+13*len(d)<=64 and finish-begin==max(fee(profiles,d,band),core[width])+head[h]
        last=finish
    passed=[]
    for c in clients:
        rid=c["row"]
        o=by[rid]
        sent,peak=deliver(ready[rid],o)
        g=max((b-a for a,b in zip(sent,sent[1:])),default=0)
        success=(len(sent)==len(refs[rid]["words"]) and sent[0]<=o.first_due and g<=o.gap and sent[-1]<=end)
        assert (len(sent),sent[0],sent[-1],g,peak,success)==(c["words"],c["first"],c["last"],c["max_gap"],c["peak"],c["passed"])
        if success:
            passed.append(rid)
    return passed


def order_replay(record,group,by,pref,refs,plans,core,head,profiles,band,end,backend):
    modes=record.get("modes",record.get("programs"))
    prog=[plans(r,m) for r,m in zip(group,modes,strict=True)]
    ix=[-1]*len(group)
    prev=0
    ready=[[] for _ in group]
    for begin,finish,lanes in record["actions"]:
        assert begin>=prev and len(set(lanes))==len(lanes)
        prev=finish
        d,w,h,pre=[],0,0,0
        for i in lanes:
            r=group[i]
            if ix[i]==-1:
                assert len(lanes)==1 and begin>=by[r].release
                pre=pref[r]
                ready[i].append(finish)
            else:
                a=prog[i][ix[i]]
                assert a.index==len(ready[i])-1
                if a.kind=="draft":
                    d.append(a.history)
                else:
                    w+=a.width
                h+=a.heads
                ready[i].extend([finish]*a.emitted)
            ix[i]+=1
        assert not (backend=="split" and d and w)
        assert 13*len(d)+w<=64 and finish-begin==pre+max(fee(profiles,d,band),core[w])+head[h]
    for i,c in enumerate(record["clients"]):
        r=group[i]
        o=by[r]
        sent,peak=deliver(ready[i],o)
        g=max((b-a for a,b in zip(sent,sent[1:])),default=0)
        assert ix[i]==len(prog[i]) and len(sent)==len(refs[r]["words"])
        assert (r,sent[0],sent[-1],g,peak)==(c["row"],c["first"],c["last"],c["max_gap"],c["buffer"])
        assert c["passed"]==(sent[0]<=o.first_due and g<=o.gap and sent[-1]<=end)
    return all(c["passed"] for c in record["clients"])


def conservative_clocks(folder,info,os,end,pref,refs,tapes,shallow,core,head,profiles):
    budget=json.loads((folder/"tolerance.json").read_bytes())
    confidence=json.loads((folder/"confidence.json").read_bytes())
    assert budget["source"]==confidence["source"]==digest(folder/"information.json")
    report={}
    for band,arms in budget["panels"].items():
        plans=setup(os,end,pref,refs,tapes,shallow,core,head,profiles,band)
        for backend,clock in arms.items():
            label=band+"/"+backend
            source=info["panels"][band]["same_choices_cut_at_start"][backend]
            net,_=build(source,os,end,pref,plans,core,head,profiles,band,backend,0)
            a=clock["minimum_savings_ppm"]
            certificate(net,a,0,"packets",clock["feasible_clock_scaled_ns"])
            if a:
                certificate(net,a-1,0,"packets",reject=clock["one_ppm_below"])
            v=clock["extra_per_paid_packet"]
            certificate(net,PPM,v["ns"],"packets",v["feasible_clock_scaled_ns"])
            certificate(net,PPM,v["ns"]+1,"packets",reject=v["next_ns_rejection"])
            for k,r in clock["stage"].items():
                grid,_=build(source,os,end,pref,plans,core,head,profiles,band,backend,int(k))
                certificate(grid,PPM,0,"packets",clock=r["witness"] if r["feasible"] else None,
                            reject=None if r["feasible"] else r["witness"])
            panel=confidence["panels"][label]
            for key,rec in panel.items():
                if key=="minimum_extra_information":
                    continue
                with_width=key.endswith("/by_width")
                score=key.split("/")[0]
                def vec(p,k):
                    if score=="product":
                        return [prod(p[:k])]
                    return p[:k] if score=="prefix" else p
                widths={int(r):{int(i):w for i,w in d.items()} for r,d in rec["widths"].items()}
                for r,m in zip(GROUP,source["modes"],strict=True):
                    terminals=[op for op in plans(r,m.partition("/")[0]) if op.kind=="block" and op.emitted]
                    for op in terminals:
                        minimal=1
                        for j in range(1,op.width):
                            value=vec(tapes[r][op.index][1],j)
                            dominated=any(all(u<=v for u,v in zip(vec(tapes[r][other.index][1],j),value,strict=True))
                                          for other in terminals if other.emitted>j and
                                          (not with_width or other.width==op.width))
                            if not dominated:
                                break
                            minimal+=1
                        assert minimal==widths[r][op.index] and minimal>=op.emitted
                grid,_=build(source,os,end,pref,plans,core,head,profiles,band,backend,0,widths)
                certificate(grid,PPM,0,"packets",clock=rec["certificate"] if rec["all_four"] else None,
                            reject=None if rec["all_four"] else rec["certificate"])
                if score!="all":
                    continue
                extra=panel["minimum_extra_information"]
                feasible_sets=[]
                errors=extra["errors"]
                for size in range(extra["minimum_extra_anchors"]+1):
                    for subset in combinations(range(len(errors)),size):
                        trial={r:d.copy() for r,d in widths.items()}
                        for i in subset:
                            v=errors[i]
                            trial[v["row"]][v["anchor"]]=v["emitted"]
                        grid,_=build(source,os,end,pref,plans,core,head,profiles,band,backend,0,trial)
                        if feasible(grid,PPM)[0]:
                            feasible_sets.append(list(subset))
                assert feasible_sets==extra["all_minimum_sets"]
                report[label]=dict(minimum_savings_ppm=a,extra_ns=clock["extra_per_paid_packet"]["ns"],
                                   suffixes_remaining=rec["stats"]["invalid_inputs"]-rec["stats"]["removed"],
                                   minimum_additional_anchors=extra["minimum_extra_anchors"])
    return report


def nonanticipation(pop,refs,tapes,shallow,core,head,profiles,logs):
    checked=0
    for o in pop:
        r=o.row
        if not refs[r]["complete"]:
            continue
        ref=refs[r]
        for m in ("slo_carry","feedback_carry"):
            original=compile_program(o,ref,tapes[r],shallow[r],m,core,head,profiles,"2048_tail")
            stops=[i for i,a in enumerate(original) if a.emitted and a.index+2<len(ref["words"])]
            for at in {stops[0],stops[len(stops)//2]}:
                root=original[at].index
                words=ref["words"][:]
                words[root+1]=words[root+1]+1
                future=[(p,[1-q for q in v]) if j>root else (p,v) for j,(p,v) in enumerate(tapes[r])]
                other=compile_program(o,ref|dict(words=words),future,shallow[r],m,core,head,profiles,"2048_tail")
                assert [a.public() for a in original[:at+1]]==[a.public() for a in other[:at+1]]
                first=next(i for i,a in enumerate(original) if a.index==root)
                future[root]=(future[root][0],[0.0]*12)
                changed=compile_program(o,ref,future,shallow[r],m,core,head,profiles,"2048_tail")
                assert original[first].public()==changed[first].public()
                checked+=2
    by={(r["panel"],r["arm"]):r["actions"] for r in logs}
    pairs=0
    for (panel,arm),actual in by.items():
        if panel!="handback_paid_guest":
            continue
        dev=by["handback_dev",arm]
        def before_reprice(events):
            before=[]
            for e in events:
                if e[0]=="prefill" and e[1]==14123:
                    return before+[e[:3]]
                before.append(e)
            return before
        assert before_reprice(actual)==before_reprice(dev)
        pairs+=1
    return dict(hidden_future_and_unpaid_confidence_checks=checked,unknown_prefill_price_pairs=pairs)


def main(folder,output):
    read=lambda n:json.loads((folder/(n+".json")).read_bytes())
    service,bound,intervals,orders,information=map(read,("service","bound","intervals","orders","information"))
    refs,tapes,shallow,panels,core,head,profiles,_=data()
    assert all(digest(Path(path))==v for path,v in service["sources"].items())
    assert orders["bound_sha256"]==intervals["bound"]==digest(folder/"bound.json")
    logs=records(folder/"service-actions.jsonl")
    summary={}
    total_cert=0
    isolated={}
    for label,pop,end,est,pref in panels:
        if not label.startswith("handback"):
            pop=[o for o in pop if o.row in shallow and refs[o.row]["complete"]]
        by={o.row:o for o in pop}
        assert list(by)==service["panels"][label]["offered"]
        note=dict(offers=len(pop),clocks_replayed=0)
        summary[label]=note
        for band in ("flat","measured","2048_tail"):
            plans=factory(pop,refs,tapes,shallow,core,head,profiles,band)
            for log in logs:
                if log["panel"]!=label or not log["arm"].startswith(band+"/"):
                    continue
                _,mode,backend,_=log["arm"].split("/")
                arm=service["panels"][label]["arms"][log["arm"]]
                assert action_replay(log["actions"],pop,refs,pref,end,plans,mode,backend,core,head,
                                     profiles,band,arm["clients"])==arm["passed"]
                note["clocks_replayed"]+=1
            if not label.startswith("handback"):
                continue
            key=label+"/"+band
            panel=bound["panels"][key]
            effective={}
            for o in pop:
                r=o.row
                assigned=[]
                if label=="handback_paid_guest" and band=="2048_tail" and refs[r]["complete"]:
                    times={m:sum(solo(a,core,head,profiles,band) for a in plans(r,m)) for m in MODES}
                    child_reads=[a for a in plans(r,"shallow_carry") if a.read_child]
                    survived=sum(refs[r]["words"][a.index+1]==shallow[r]["reads"][a.index][o.depth//2-1]
                                 and a.index+2<len(refs[r]["words"]) for a in child_reads)
                    isolated[r]=dict(native_words=len(refs[r]["words"]),local_ns=times,
                                     speculative_half_heads=len(child_reads),on_surviving_child=survived)
                if refs[r]["complete"] and o.release+pref[r]<=o.first_due:
                    for mode in MODES:
                        trace=plans(r,mode)
                        ancestry(trace,refs[r],tapes[r],shallow[r])
                        latest,_=local(o,trace,pref[r],end,core,head,profiles,band)
                        assert latest==panel["isolated"][str(r)]["programs"][mode]["latest_start"]
                        if latest>=o.release:
                            assigned.append(mode)
                        if band=="flat" and label=="handback_paid_guest":
                            price=sum(solo(a,core,head,profiles,band) for a in trace)
                            if mode in ("mask","mask_pause"):
                                old=original_mask(refs[r],tapes[r],core,head,profiles["fastest"][1],mode=="mask_pause")
                                assert price==old["ordinary_ns"]
                            if mode=="shallow":
                                old=original_half([o],end,shallow,pref,core,head,"deadline","half",stop_on_miss=False)
                                assert price==old["end_ns"]-o.release-pref[r]
                else:
                    n=len(refs[r]["words"])-1
                    floor=n*o.depth*min(Fraction(core[w],w) for w in range(1,14))
                    assert o.release+pref[r]>o.first_due or o.release+pref[r]+floor>min(end,o.first_due+n*o.gap)
                assert assigned==list(panel["allowed"].get(str(r),{}).get("programs",{}))
                if assigned:
                    effective[r]=assigned
            for backend in ("split","mix"):
                exclusions=[]
                arm=panel[backend]
                for cert in arm["exclusions"]:
                    g=cert["rows"]
                    check_dual(g,by,refs,pref,end,plans,effective,core,head,profiles,band,backend,cert)
                    exclusions.append(set(g))
                    total_cert+=1
                valid=[(pop[0].row,*tail) for k in range(len(pop))
                       for tail in combinations(list(by)[1:],k)]
                count=len(valid)
                valid=[v for v in valid if set(v)<=effective.keys() and not any(s<=set(v) for s in exclusions)]
                large=max(map(len,valid))
                assert large==arm["upper"] and {v for v in valid if len(v)==large}==set(map(tuple,arm["largest_unexcluded"]))
                for record in intervals["panels"].get(key,[]) if backend=="mix" else ():
                    if record["certificate"]:
                        g=record["rows"]
                        check_dual(g,by,refs,pref,end,plans,effective,core,head,profiles,band,backend,
                                   record["certificate"],record["cuts"])
                        valid=[v for v in valid if not set(g)<=set(v)]
                        total_cert+=1
                note[band+"/"+backend]=dict(subsets=count,upper=max(map(len,valid)),excluded_by_certificates=len(exclusions))
            for rec in orders["panels"].get(key,[]):
                if "actions" in rec:
                    order_replay(rec,rec["rows"],by,pref,refs,plans,core,head,profiles,band,end,rec["backend"])
        if label!="handback_paid_guest":
            continue
        controls={}
        for band,items in information["panels"].items():
            expanded=setup(pop,end,pref,refs,tapes,shallow,core,head,profiles,band)
            for label2,choices in scenarios():
                case=items[label2]
                outcomes={}
                for r,names in choices.items():
                    for name in names:
                        tr=expanded(r,name)
                        if tr:
                            ancestry(tr,refs[r],tapes[r],shallow[r])
                for backend in ("split","mix"):
                    if backend not in case:
                        continue
                    rec=case[backend]
                    if rec["certificate"]:
                        check_dual(GROUP,by,refs,pref,end,expanded,choices,core,head,profiles,band,backend,
                                   rec["certificate"],case["cuts"])
                        total_cert+=1
                        outcomes[backend]="excluded"
                    elif "actions" in rec:
                        if order_replay(rec,GROUP,by,pref,refs,expanded,core,head,profiles,band,end,backend):
                            outcomes[backend]="four_attained"
                    elif rec.get("ordinary_fallback"):
                        assert outcomes["split"]=="four_attained"
                        outcomes[backend]="ordinary_witness"
                controls[band+"/"+label2]=outcomes
        summary[label]["information_controls"]=controls
    _,pop,end,_,pref=panels[0]
    tolerances=conservative_clocks(folder,information,[o for o in pop if o.row in GROUP],end,pref,
                                   refs,tapes,shallow,core,head,profiles)
    visibility=nonanticipation(pop,refs,tapes,shallow,core,head,profiles,logs)
    old=json.loads(Path("evidence/220/witnesses.json").read_bytes())["panels"]["handback_paid_guest/split"]
    original=next(r for r in old if r["group"]==list(GROUP))
    assert original["actions"]==information["panels"]["flat"]["both_oracles"]["split"]["actions"]
    with output.open("x") as f:
        json.dump(dict(certificates=total_cert,panels=summary,isolated=isolated,clock_controls=tolerances,
                       causal_controls=visibility,e220_ordinary_priced_dispatches_recovered=len(original["actions"]),
                       inputs={p.name:digest(p) for p in sorted(folder.iterdir()) if p.stem in
                               ("bound","intervals","orders","information","service","service-actions","confidence","tolerance")}),
                  f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.folder,args.output)
