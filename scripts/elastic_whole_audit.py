"""Independently replay native calendars and validate rational whole-window exclusion and coverage proofs."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
import gzip
from itertools import combinations, permutations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_source_audit import action_replay, ancestry, deliver
from elastic_source_information import oracle
from elastic_source_program import fee, solo
from elastic_source_service import factory
from elastic_whole_inputs import data, full_window, outcome, prices


PPM=10**6


def logs(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]


def fields(key,refs,tapes,observed):
    q,s,mask,panel,world=key.split("/")[:5]
    os=full_window(int(q[1:]),int(s[1:]))
    if mask=="known":
        os=[o for o in os if o.row in tapes]
    pref=prices(os,observed,panel)
    sizes={o.row:o.cap if world=="announced" else outcome(o,refs,world) for o in os}
    return os,pref,sizes


def public_clock(o,ready):
    sent,peak=deliver(ready,o)
    gap=max((b-a for a,b in zip(sent,sent[1:])),default=0)
    return sent, dict(first=sent[0],last=sent[-1],max_gap=gap,peak=peak,words=len(sent),
                      passed=sent[0]<=o.first_due and gap<=o.gap)


def native_replay(actions,rec,os,pref,sizes,core,head):
    by={o.row:o for o in os}
    positions,visits={},Counter()
    prev=0
    for kind,start,end,work in actions:
        assert start>=prev
        if kind=="prefill":
            assert work not in positions and start>=by[work].release and end-start==pref[work]
            positions[work]=[end]
        else:
            assert kind=="core" and 0<len(set(work))==len(work)
            emit=[]
            for r in work:
                assert r in positions and len(positions[r])<sizes[r]
                visits[r]+=4
                if visits[r]%by[r].depth==0:
                    emit.append(r)
            assert end-start==4*core[len(work)]+head[len(emit)]
            for r in emit:
                positions[r].append(end)
        prev=end
    assert {c["row"] for c in rec["clients"]}==set(positions)
    assert set(positions).isdisjoint(map(int,rec["declined"])) and len(positions)+len(rec["declined"])==len(os)
    prefixes=0
    for c in rec["clients"]:
        r=c["row"]
        assert visits[r]==(sizes[r]-1)*by[r].depth
        sent,details=public_clock(by[r],positions[r])
        assert all(c[k]==v for k,v in details.items())
        if c["passed"]:
            # Every prefix of these exact booked send times is a legal client stream.
            assert all(ready<=published for ready,published in zip(positions[r],sent,strict=True))
            prefixes+=len(sent)
    return prefixes


@cache
def part_rate(core,draft,kind):
    limit=len(core)-1
    best=[[-1]*(limit+1) for _ in range(limit+1)]
    best[0][0]=0
    # Unordered integer partitions by width; the constructor uses ordered lane additions.
    unit=min(core[w]//w for w in range(1,14))
    for k in range(1,14):
        for v in range(1,limit+1):
            for w in range(k,limit+1):
                if best[v-1][w-k]>=0:
                    best[v][w]=max(best[v][w],best[v-1][w-k]+core[k])
    result=[PPM]*(limit+1)
    for v,group in enumerate(best):
        for w,time in enumerate(group):
            if time<0:
                continue
            for d in range((limit-w)//13+1):
                if (not v and not d) or (d and kind in ("given","critical")) or (v and d and kind=="split"):
                    continue
                ns=max(core[w],draft[d])
                earned=w*unit if kind=="given" else time+d*draft[1]
                numerator=PPM*earned
                result[v+d]=max(result[v+d],-(-numerator//ns))
    for k in range(1,limit+1):
        result[k]=max(result[k],result[k-1])
    return tuple(result)


@cache
def change(core,k,depth,n):
    limit=depth*(n-1)
    costs=[0]+[10**22]*limit
    # Unbounded min-cost width multiset, order irrelevant.
    for width in range(1,k+1):
        for total in range(width,limit+1):
            costs[total]=min(costs[total],core[width]+costs[total-width])
    return tuple(costs)


def independent_prefix(o,n,refs,tapes,core,draft,mode):
    if mode=="given":
        return [j*o.depth*min(core[w]//w for w in range(1,14)) for j in range(n)]
    if mode=="critical":
        return [0]+[change(tuple(core),min(j,13),o.depth,n if j>=13 else j+1)[o.depth*j] for j in range(1,n)]
    s=[0]
    for end in range(1,n):
        options=[]
        for start in range(max(0,end-13),end):
            k=end-start
            if k>1 and o.row in tapes:
                if tapes[o.row][start][0][:k-1]!=refs[o.row]["words"][start+1:end]:
                    continue
            options.append(s[start]+o.depth*core[k]+(draft[1] if k>1 else 0))
        s.append(min(options))
    return s


@cache
def last_start(contract):
    n=len(contract)
    # Latest permissible start of the first member of each subset, in reverse time.
    latest=[10**25]+[-1]*((1<<n)-1)
    for mask in range(1,len(latest)):
        bits=mask
        while bits:
            bit=bits&-bits
            r,d,p=contract[bit.bit_length()-1]
            t=min(d,latest[mask-bit])-p
            if t>=r:
                latest[mask]=max(latest[mask],t)
            bits-=bit
    return max(i.bit_count() for i,v in enumerate(latest) if v>=0)


def constraint(tag,os,pref,native_lengths,refs,tapes,core,draft,prices_cache):
    by={o.row:o for o in os}
    kind=tag[0]
    if kind in ("solo","prefill_pair","prefill_set"):
        ids=tag[1] if kind=="prefill_set" else tag[1:]
        cap=last_start(tuple((by[r].release,by[r].first_due,pref[r]) for r in ids))
        lim={"solo":0,"prefill_pair":1}.get(kind,tag[-1])
        assert cap<=lim
        coeff={r:int(r in ids) for r in by}
    else:
        pin=kind=="pin"
        if pin:
            _,tariff,a,b,selected=tag
        else:
            tariff,a,b=tag
            selected=list(by)
        lim=b-a
        possible=sum(native_lengths[r]>1 and by[r].release+pref[r]<b and
                     a<by[r].first_due+(native_lengths[r]-1)*by[r].gap for r in by)
        count=len(selected) if pin else possible
        rate=part_rate(tuple(core),tuple(draft),tariff)[count]
        coeff={}
        for r,o in by.items():
            coeff[r]=max(0,pref[r]-max(0,a-o.release)-max(0,o.first_due-b))
            if r not in selected:
                continue
            key=r,native_lengths[r],tariff
            if key not in prices_cache:
                prices_cache[key]=independent_prefix(o,native_lengths[r],refs,tapes,core,draft,tariff)
            # Verify against every word deadline, including those after b.
            need=max(t-max(0,o.first_due+j*o.gap-b) for j,t in enumerate(prices_cache[key]))
            private=max(0,need-max(0,a-o.release-pref[r]))
            coeff[r]+=private*PPM//rate
    return coeff,lim


def check_dual(c,os,pref,native_lengths,refs,tapes,core,draft,prices_cache):
    scale=c["scale"]
    credit=Counter()
    total=Fraction(0)
    for part in c["dual"]:
        coeff,lim=constraint(part["kind"],os,pref,native_lengths,refs,tapes,core,draft,prices_cache)
        if "cover" in part:
            ids=part["cover"]
            assert sum(coeff[r] for r in ids)>lim and len(ids)==len(set(ids))
            lim=len(ids)-1
            coeff={o.row:int(o.row in ids) for o in os}
            norm=1
        else:
            norm=max(1,lim)
        y=Fraction(part["y"],norm)
        assert y>=0
        total+=y*lim
        for r,value in coeff.items():
            credit[r]+=y*value
    upper=(total+sum(max(0,scale-credit[o.row]) for o in os))/scale
    assert upper==Fraction(c["exact"]) and c["upper"]==upper.numerator//upper.denominator


def ordered_check(rec,os,sizes,pref,refs,tapes,core,head,profiles):
    plans=factory(os,refs,tapes,{},core,head,profiles,"2048_tail")
    by={o.row:o for o in os}
    finish=0
    last=-1
    for client in rec["clients"]:
        r=client["row"]
        o=by[r]
        assert last<r and client["begin"]==max(finish,o.release)
        last=r
        clock=client["begin"]+pref[r]
        ready=[clock]
        mode=client["mode"]
        if mode=="native":
            for _ in range(sizes[r]-1):
                clock+=o.depth*core[1]+head[1]
                ready.append(clock)
        elif mode=="first_error":
            for k in client["blocks"]:
                i=len(ready)-1
                assert 1<=k<=13 and tapes[r][i][0][:k-1]==refs[r]["words"][i+1:i+k]
                if k>1:
                    clock+=fee(profiles,[o.prompt+i],"2048_tail")+head[13]
                clock+=o.depth*core[k]+head[k]
                ready.extend([clock]*k)
        else:
            tr=plans(r,mode)
            ancestry(tr,refs[r],tapes[r],None)
            for op in tr:
                clock+=solo(op,core,head,profiles,"2048_tail")
                ready.extend([clock]*op.emitted)
        _,expected=public_clock(o,ready)
        assert expected.pop("passed") and len(ready)==sizes[r]
        assert all(client[k]==v for k,v in expected.items())
        finish=clock
    assert rec["count"]==len(rec["clients"]) and rec["end"]==finish


def pairing(chronicles,os,pref1,pref2,l1,l2):
    left,right=chronicles
    done,visit_count=Counter(),Counter()
    for a,b in zip(left,right):
        k,s,e,g=a
        assert (k,s,g)==(b[0],b[1],b[3])
        # Repricing becomes visible only at the end of this prefill.
        if k=="prefill" and pref1[g]!=pref2[g]:
            assert e!=b[2]
            return
        assert a==b
        if k=="prefill":
            if min(l1[g],l2[g])==1<max(l1[g],l2[g]):
                return
            done[g]=1
        else:
            for r in g:
                depth=os[r].depth
                visit_count[r]+=4
                if visit_count[r]%depth==0:
                    done[r]+=1
                    if done[r]==min(l1[r],l2[r]) and l1[r]!=l2[r]:
                        return
    assert left==right


def identified(id_data,group,refs,core,head,pref):
    by={o.row:o for o in group}
    earliest = {o.row: outcome(o, refs, "earliest") for o in group}
    partial = {o.row: len(refs[o.row]["words"]) for o in group
               if o.row in refs and not refs[o.row]["complete"]}
    assert {int(r): n for r, n in id_data["earliest_compatible_lengths"].items()} == earliest
    assert {int(r): n for r, n in id_data["known_partial"].items()} == partial
    def valid(sequence):
        end=0
        for r,begin,first,finish,n in sequence:
            o=by[r]
            assert begin>=max(end,o.release) and first==begin+pref[r]<=o.first_due
            assert finish==first+(n-1)*(o.depth*core[1]+head[1]) and o.depth*core[1]+head[1]<=o.gap
            end=finish
    test=id_data["common_length_floor"]
    valid(test["positive"])
    floor = test["largest"]
    assert len({row[0] for row in test["positive"]}) == len(test["positive"])
    for r, _, _, _, n in test["positive"]:
        assert n == max(earliest[r], min(floor, outcome(by[r], refs, "cap")))
    fresh = 0
    for o in group:
        length = min(o.cap, floor)
        if (o.row not in refs or not refs[o.row]["complete"]) and length > partial.get(o.row, 0):
            fresh += pref[o.row] + (length - 1) * (o.depth * core[1] + head[1])
    assert fresh == test["from_fresh_uncached_native_serial_ns"]
    limit=id_data["capped_oracle_upper"]
    # Independently maximize the number at the next floor by placing requests in
    # order via a descending in-place cardinality DP; validate the predecessor witness above.
    sizes={o.row:max(outcome(o,refs,"earliest"),min(test["next_value"],outcome(o,refs,"cap"))) for o in group}
    finish=[0]+[10**23]*len(group)
    for o in group:
        for k in reversed(range(1,len(finish))):
            first=max(finish[k-1],o.release)+pref[o.row]
            if first<=o.first_due:
                finish[k]=min(finish[k],first+(sizes[o.row]-1)*(o.depth*core[1]+head[1]))
    assert sum(v<10**23 for v in finish)-1==test["at_next"]<=limit
    assert test["largest"]==0 or len(test["positive"])>limit
    deletion=id_data["deletion"]
    minimum=deletion["min_distinct_observations"]
    chosen=set(deletion["one_minimum_selection"])
    assert len(chosen)==minimum and chosen<=set(deletion["missing_rows"])
    groups=id_data["earliest_causal_and_ordinary"].values()
    assert all(len(set(rows)-chosen)<=limit for rows in groups)
    # In these panels the largest single required deletion matches the exhibited simultaneous set.
    assert minimum==max(0,max(map(len,groups))-limit)


def serialization(panel,events,os,refs,core,head,profiles):
    by={o.row:o for o in os}
    kept=set(panel["native_passed"])
    for control,variants in (("all",panel["ordinary_virtual_clock"]),("survivors",panel["survivors_only"])):
        for method,rec in variants.items():
            now=joint=cost=0
            ready,aligned,edges={},{},set()
            for event in events:
                if event[0]=="prefill":
                    _,r,a,b=event
                    if control=="survivors" and r not in kept:
                        continue
                    start=max(now,a if control=="all" else by[r].release)
                    now=start+b-a
                    ready[r]=[now]
                    aligned[r]=[now]
                    continue
                _,a,b,entries=event
                rows=[v for v in entries if control=="all" or v[0] in kept]
                if not rows:
                    continue
                d=[v for v in rows if v[1]=="draft"]
                v=[x for x in rows if x[1]!="draft"]
                f=fee(profiles,[x[4] for x in d],"2048_tail")
                p=core[sum(x[2] for x in v)]
                hd,hv=sum(x[3] for x in d),sum(x[3] for x in v)
                mixed=max(f,p)+head[hd+hv]
                separate=f+p+head[hd]+head[hv]
                if d and v:
                    joint+=1
                    edges.update(tuple(sorted((x[0],y[0]))) for x in d for y in v)
                at=max(now,a) if control=="all" else now
                now=at+(mixed if method=="ideal" else separate)
                when=at+p+head[hv] if method=="target_first" else now
                cost+=separate-mixed
                for x in v:
                    ready[x[0]].extend([when]*x[-1])
                    aligned[x[0]].extend([max(when,b) if control=="all" else when]*x[-1])
            assert joint==rec["joint"] and cost==rec["additional_role_time_ns"] and now==rec["drain_ns"]
            assert sorted(map(list,edges))==rec["edges"]
            for label,clock in (("clients",ready),("aligned",aligned)):
                assert set(map(int,rec[label]))==set(clock)
                for r,times in clock.items():
                    _,vals=public_clock(by[r],times)
                    vals["passed"] &= len(times)==len(refs[r]["words"])
                    assert vals==rec[label][str(r)]
    graph={tuple(v) for v in panel["surviving_mixed_edges"]}
    assert graph=={tuple(v) for v in panel["ordinary_virtual_clock"]["ideal"]["edges"] if set(v)<=kept}
    largest=max((len(g) for k in range(len(kept)+1) for g in combinations(kept,k)
                 if all(not set(edge)<=set(g) for edge in graph)),default=0)
    independent=set(panel["independent_subset"])
    assert len(independent)==largest and independent<=kept and all(not set(e)<=independent for e in graph)


def integer_sets(study,os,pref,n,refs,tapes,core,draft,lookup):
    by={o.row:o for o in os}
    eligible=[o.row for o in os if o.release+pref[o.row]<=o.first_due]
    assert set(study["singleton_ineligible"])==set(by)-set(eligible)
    for k,data in study["candidates"].items():
        seen=set(map(tuple,data["surviving"]))
        for record in data["certificates"]:
            all_ids=record["rows"]
            assert tuple(all_ids) not in seen
            seen.add(tuple(all_ids))
            if "basic" in record:
                coeff,supply=constraint(record["basic"],os,pref,n,refs,tapes,core,draft,lookup)
                required=sum(coeff[r] for r in all_ids)
            else:
                a,b=record["interval"]
                selected=record["pinned"]
                rate=record["prefill_rate"]
                tariff=record["tariff"]
                rates=list(part_rate(tuple(core),tuple(draft),tariff))
                rates[0]=0
                required=0
                checkpoints={a,b}
                for r in all_ids:
                    o=by[r]
                    p=pref[r]
                    required+=rate*max(0,p-max(0,a-o.release)-max(0,o.first_due-b))
                    checkpoints.update(t for t in (o.release,o.first_due,o.release+p,o.first_due+(n[r]-1)*o.gap) if a<t<b)
                    if r in selected:
                        key=r,n[r],tariff
                        if key not in lookup:
                            lookup[key]=independent_prefix(o,n[r],refs,tapes,core,draft,tariff)
                        before=max(0,a-o.release-p)
                        charge=max(max(0,t-before-max(0,o.first_due+j*o.gap-b))
                                   for j,t in enumerate(lookup[key]))
                        required+=PPM*charge
                ticks=sorted(checkpoints)
                supply=0
                for s,e in zip(ticks,ticks[1:]):
                    allow=any(by[r].release<=s<by[r].first_due for r in all_ids)
                    active=sum(by[r].release+pref[r]<=s<by[r].first_due+(n[r]-1)*by[r].gap for r in selected)
                    supply+=(e-s)*max(rate*allow,rates[active])
            assert required==record["required"] and supply==record["supply"] and required>supply
        assert seen==set(combinations(eligible,int(k)))


def compose(case,os,pref,refs,tapes,core,head,profiles):
    by={o.row:o for o in os}
    outside=[]
    for side,begin0 in (("before",0),("after",case["central_end"])):
        t=begin0
        for r,begin,first,end,n in case[side]:
            o=by[r]
            unit=o.depth*core[1]+head[1]
            assert t<=begin and o.release<=begin and first==begin+pref[r]<=o.first_due
            assert n==len(refs[r]["words"]) and unit<=o.gap and end==first+(n-1)*unit
            outside.append(r)
            t=end
        if side=="before":
            before_end=t
    results={}
    for name,c in case["cases"].items():
        group=c["group"]
        for tr in c["trials"]:
            if "actions" not in tr:
                continue
            plans=factory([by[r] for r in group],refs,tapes,{},core,head,profiles,"2048_tail")
            mode=tr["local"]
            seq={r:(oracle(by[r],refs[r],tapes[r],pref[r],case["central_end"],core,head,profiles,"2048_tail",mode)
                    if mode=="oracle_full" else plans(r,mode)) for r in group}
            for r,s in seq.items():
                ancestry(s,refs[r],tapes[r],None)
            pos={r:-1 for r in group}
            ready={r:[] for r in group}
            last=before_end
            for a,b,selected in tr["actions"]:
                assert last<=a<b<=case["central_end"] and len(selected)==len(set(selected))
                d=[]
                pre=w=h=0
                for i in selected:
                    r=group[i]
                    if pos[r]==-1:
                        assert a>=by[r].release and len(selected)==1
                        pre=pref[r]
                        ready[r].append(b)
                    else:
                        op=seq[r][pos[r]]
                        if op.kind=="draft":
                            d.append(op.history)
                        else:
                            w+=op.width
                        h+=op.heads
                        ready[r].extend([b]*op.emitted)
                    pos[r]+=1
                assert not (d and w) and 13*len(d)+w<=64
                assert b-a==pre+fee(profiles,d,"2048_tail")+core[w]+head[h]
                last=b
            for row in tr["clients"]:
                r=row["row"]
                _,v=public_clock(by[r],ready[r])
                assert len(ready[r])==len(refs[r]["words"]) and v["passed"]
                assert all(v[k]==row[k] for k in ("first","last","words","max_gap"))
                assert v["peak"]==row["buffer"] and pos[r]==len(seq[r])
            assert sorted(outside+group)==tr["full_window_passed"]
            results[name]=len(tr["full_window_passed"])
    return results


def main(folder,output):
    read=lambda n:json.loads((folder/(n+".json")).read_bytes())
    reserve,blocks,basic,tight,ident=map(read,("reserve","blocks","bound","tight","identification"))
    serial,sets,cohorts=map(read,("serialize","sets","cohorts"))
    refs,tapes,core,head,profiles,observed,sources=data()
    for v in (reserve,blocks,basic,tight):
        assert v["sources"]==sources and all(digest(Path(k))==v for k,v in sources.items())
    assert all(digest(folder/k)==v for k,v in ident["inputs"].items())
    assert all(digest(folder/k)==v for k,v in serial["inputs"].items())
    assert sets["source"]==digest(folder/"tight.json") and cohorts["source"]==digest(folder/"blocks.json")
    cache={}
    panels={}
    for key in basic["panels"]:
        os,pref,sizes=fields(key,refs,tapes,observed)
        for src in (basic,tight):
            c=src["panels"][key]
            check_dual(c,os,pref,sizes,refs,tapes,core,profiles["fastest"],cache)
        panels[key]=min(s["panels"][key]["upper"] for s in (basic,tight))
    native=dict(logs(folder/"reserve-actions.jsonl.gz"))
    prefix_checks=0
    for key,actions in native.items():
        os,pref,sizes=fields(key,refs,tapes,observed)
        rec=reserve["panels"][key]
        count=native_replay(actions,rec,os,pref,sizes,core,head)
        if "/announced/" in key:
            prefix_checks+=count
    causal_checks=0
    for key,actions in native.items():
        if not key.endswith(("/reserve","/reserve_dev")):
            continue
        for other in (key.replace("/dev/","/paid/"),key.replace("/earliest/","/cap/")):
            if other==key:
                continue
            os,p1,l1=fields(key,refs,tapes,observed)
            _,p2,l2=fields(other,refs,tapes,observed)
            pairing((actions,native[other]),{o.row:o for o in os},p1,p2,l1,l2)
            causal_checks+=1
    paid=logs(folder/"blocks-actions.jsonl.gz")
    for key,arm,trace in paid:
        os,pref,_=fields(key+"/cap",refs,tapes,observed)
        plans=factory(os,refs,tapes,{},core,head,profiles,"2048_tail")
        mode,backend=arm.split("/")
        for o in os:
            ancestry(plans(o.row,mode),refs[o.row],tapes[o.row],None)
        end=max(o.first_due+(o.cap-1)*o.gap for o in os)
        clients=blocks["online"][key][arm]["clients"]
        assert action_replay(trace,os,refs,pref,end,plans,mode,backend,core,head,profiles,"2048_tail",clients)==blocks["online"][key][arm]["passed"]
        if backend=="mix":
            serialization(serial["panels"][key+"/"+arm],trace,os,refs,core,head,profiles)
    for key,options in blocks["ordered"].items():
        os,pref,sizes=fields(key,refs,tapes,observed)
        for record in options.values():
            ordered_check(record,os,sizes,pref,refs,tapes,core,head,profiles)
    for key,panel in ident["panels"].items():
        os,pref,_=fields(key+"/cap",refs,tapes,observed)
        assert panel["capped_oracle_upper"]==panels[key+"/cap/given"]
        for label,group in panel["earliest_causal_and_ordinary"].items():
            name=key+"/earliest"
            if label.startswith("ordered_"):
                original=[c["row"] for c in blocks["ordered"][name][label[8:]]["clients"]]
            else:
                original=reserve["panels"][name+"/"+label]["passed"]
            assert original==group
        identified(panel,os,refs,core,head,pref)
    for key,orders in tight["first_token_permutations"].items():
        scale,price=key.split("/")
        os,pref,_=fields(f"q3/{scale}/known/{price}/cap",refs,tapes,observed)
        by={o.row:o for o in os}
        assert {tuple(r["order"]) for r in orders}==set(permutations(by))
        for r in orders:
            clock=0
            through=[]
            for rid in r["order"]:
                o=by[rid]
                clock=max(clock,o.release)+pref[rid]
                through.append([rid,clock,o.first_due])
                if clock>o.first_due:
                    break
            assert through==r["through"] and r["feasible"]==(through[-1][1]<=through[-1][2])
    os,pref,n=fields("q2/x20/known/paid/cap",refs,tapes,observed)
    integer_sets(sets,os,pref,n,refs,tapes,core,profiles["fastest"],cache)
    assembled=compose(cohorts,os,pref,refs,tapes,core,head,profiles)
    inputs={p.name:digest(p) for p in sorted(folder.iterdir()) if p.suffix in (".json",".gz")
            and p.name in ("reserve.json","blocks.json","bound.json","tight.json","identification.json",
                           "serialize.json","cohorts.json","sets.json","reserve-actions.jsonl.gz","blocks-actions.jsonl.gz")}
    with output.open("x") as f:
        json.dump(dict(verified_panels=panels,dual_certificates=2*len(panels),native_logs=len(native),
                       causal_prefix_pairs=causal_checks,announced_passing_prefixes=prefix_checks,
                       same_drafter_logs=len(paid),ordered_clocks=2*len(blocks["ordered"]),
                       split_virtual_counterfactuals=len(serial["panels"]),ordinary_composed=assembled,
                       enumerated_high_cardinality_groups=sum(len(d["certificates"])+len(d["surviving"]) for d in sets["candidates"].values()),
                       prefill_permutations=96,inputs=inputs),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.folder,args.output)
