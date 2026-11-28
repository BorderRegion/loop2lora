"""Independently replay the E220 numerical, capacity, publication and retiming witnesses."""

import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest, records
from elastic_arrival_schedule import load_refs, run
from elastic_entry_sources import LOGS
from elastic_entry_wave import buffered_delivery
from elastic_flood_audit import check_panel, check_service, check_work
from elastic_role_clock import PPM, network
from elastic_role_prices import MERGED, OUT, cohorts, read_inputs


def matched(words,gold):
    n=0
    for x,y in zip(words,gold):
        if x!=y:
            break
        n+=1
    return n


def inspect_last(r,tape,h,report,core,head,fee):
    n=len(h)
    base=fee+head[13]
    dist=[[None,None] for _ in range(n+1)]
    dist[0][0]=0
    def improve(j,carry,t):
        old=dist[j][carry]
        if old is None or t<old:
            dist[j][carry]=t
    for i in range(n):
        plain,pre=dist[i]
        if plain is not None:
            improve(i,1,plain+base)
            improve(i+1,0,plain+r["depth"]*core[1]+head[1])
        pre=dist[i][1]
        if pre is None:
            continue
        for w in range(1,min(13,r["cap"]-i-1)+1):
            j=i+min(w,h[i]+1,n-i)
            t=pre+r["depth"]*core[w]+head[w]
            improve(j,0,t)
            if w<=h[i] and j<n:
                mixed=(r["depth"]-1)*core[w]+max(fee,core[w])+head[13+w]
                improve(j,1,pre+mixed)
    assert dist[-1][0]==report["oracle_last_visit"]["ns"]
    for plan in report["online"].values():
        plain=pipe=0
        i=0
        retained=False
        used=0
        for root,w,bought,ahead,keep,out in plan["steps"]:
            assert root==i
            normal=r["depth"]*core[w]+head[w]
            plain+=normal+base*bought
            pipe+=normal+base*(bought and not retained)
            if bought:
                used+=retained
                assert out==min(w,h[i]+1,n-i)
            else:
                assert w==out==1 and not ahead and not retained
            if ahead:
                assert bought and w<13
                pipe+=max(0,fee-core[w])+head[13+w]-head[w]
            assert keep==(ahead and h[i]>=w and i+w<n)
            retained=keep
            i+=out
        assert (i,plain,pipe,used)==(n,plan["ordinary_ns"],plan["overlap_ns"],plan["used"])


def certificate(net,alpha,amount,charge,clock=None,reject=None):
    n,edges,upper=net
    vals=[PPM*(e.fixed+amount*getattr(e,charge))-alpha*e.saving for e in edges]
    if clock is not None:
        assert len(clock)==n and min(clock)>=0
        assert all(clock[e.dest]-clock[e.source]>=v for e,v in zip(edges,vals,strict=True))
        assert all(clock[i]<=PPM*limit for i,limit in upper.items())
    if reject:
        seq=reject["edges"]
        assert seq and all(edges[a].dest==edges[b].source for a,b in zip(seq,seq[1:]))
        rhs=sum(vals[i] for i in seq)
        if reject["kind"]=="cycle":
            assert edges[seq[0]].source==edges[seq[-1]].dest and rhs>0
        else:
            end=edges[seq[-1]].dest
            assert end==reject["node"] and rhs>PPM*upper[end]


def service_witness(w,offers,refs,tapes,end,pref,core,head,fee,mode,bands):
    by_id={o.row:o for o in offers}
    state={r:dict(ix=0,visit=0,ready=[],draft=None,width=None) for r in w["group"]}
    last=0
    for begin,finish,selected in w["actions"]:
        assert last<=begin
        last=finish
        d=pos=projections=prefill=0
        histories=[]
        for i in selected:
            rid=w["group"][i]
            s=state[rid]
            kind,k,out,h=w["programs"][i][s["ix"]]
            s["ix"]+=1
            if kind=="prefill":
                assert len(selected)==1 and not s["ready"] and begin>=by_id[rid].release
                prefill=pref[rid]
            elif kind=="draft":
                assert s["visit"]==0 and s["draft"] is None
                s["draft"]=tapes[rid][len(s["ready"])-1][0]
                histories.append(refs[rid]["prompt_length"]+len(s["ready"])-1)
                d+=1
            else:
                pos+=k
                if s["visit"]==0:
                    s["width"]=k
                assert s["width"]==k
                s["visit"]+=1
                if s["visit"]==by_id[rid].depth:
                    start=len(s["ready"])
                    if k>1:
                        assert s["draft"][:k-1]==refs[rid]["words"][start:start+k-1]
                    assert out==h==k
                    s["draft"],s["visit"]=None,0
                else:
                    assert h==out==0
            projections+=h
            s["ready"].extend([finish]*out)
        draft=fee[d]
        if bands:
            draft=max(draft,bands["512"][sum(128<x<=2048 for x in histories)],
                      bands["2048"][sum(512<x<=2048 for x in histories)])
        assert mode!="split" or not (d and pos)
        role=draft+core[pos] if mode=="split" else max(draft,core[pos])
        assert 13*d+pos<=64 and finish-begin==prefill+role+head[projections]
    for c in w["clients"]:
        r=c["row"]
        ready=state[r]["ready"]
        due,queued=by_id[r].first_due,0
        delivered=[]
        for t in ready:
            while queued and due<=t:
                delivered.append(due)
                due+=by_id[r].gap
                queued-=1
            queued+=1
            if t>=due or queued==32:
                delivered.append(t)
                due=t+by_id[r].gap
                queued-=1
        delivered.extend([ready[-1]]*queued)
        gap=max((b-a for a,b in zip(delivered,delivered[1:])),default=0)
        assert len(delivered)==len(refs[r]["words"])==c["words"]
        assert (delivered[0],delivered[-1],gap)==(c["first"],c["last"],c["max_gap"])
        assert c["passed"]==(delivered[0]<=by_id[r].first_due and gap<=by_id[r].gap and delivered[-1]<=end)


def late_requests(offers,end,pref,core,head,last,survivors):
    """Test the paid shallow and packet paths separately on the late member of each viable four."""
    shallow_refs=load_refs(LOGS)
    late={14127,14130}
    assert all(late.intersection(group) for group in survivors)
    result={}
    for o in offers:
        if o.row not in late:
            continue
        trial=run([o],end,shallow_refs,pref,core,head,"deadline","half",log=True,stop_on_miss=False)
        ready=[e[3] if e[0]=="prefill" else e[2] for e in trial["events"] if e[0]=="prefill" or o.row in e[6]]
        delivered,peak=buffered_delivery(ready,o,32)
        assert len(delivered)==len(shallow_refs[o.row]["words"])
        gap=max(b-a for a,b in zip(delivered,delivered[1:]))
        assert delivered[0]<=o.first_due and gap<=o.gap and delivered[-1]<=end
        row=last["streams"][str(o.row)]
        result[o.row]=dict(available_after_prefill_ns=end-o.release-pref[o.row],native_decode_ns=row["native_ns"],
            packet_regular_decode_ns=row["online"]["always"]["ordinary_ns"],
            packet_two_word_pause_decode_ns=row["online"]["short_pause"]["ordinary_ns"],
            shallow_half_first_delivery_ns=delivered[0],shallow_half_last_delivery_ns=delivered[-1],
            shallow_half_max_gap_ns=gap,shallow_half_buffer=peak,shallow_half_words=len(delivered))
    return result


def main(output):
    refs,tapes,_=read_inputs()
    panels,core,head=cohorts(refs)
    price=json.loads((OUT/"prices.json").read_bytes())
    last=json.loads((OUT/"last-visit.json").read_bytes())
    reports=[]
    for prefix in ("","history-"):
        path=OUT/(prefix+"witnesses.json")
        plans=json.loads(path.read_bytes())["panels"]
        clocks=json.loads((OUT/(prefix+"clock-budgets.json")).read_bytes())
        assert clocks["source"]==digest(path)
        reports.append((prefix,plans,clocks))
    assert last["source"]==digest(MERGED)
    assert all(digest(Path(p))==v for p,v in price["inputs"].items())
    fee=price["draft_core_ns"]["fastest"]
    all_prices={mode:{(d,w):(max(fee[d],core[w]) if mode=="overlap" else fee[d]+core[w])
                      for d in range(len(fee)) for w in range(len(core))} for mode in ("overlap","split")}
    work={"panels":{}}
    for k,record in price["work"].items():
        b,depth=k.split("/")
        work["panels"].setdefault(b,{})[depth]=record
    check_work(work,all_prices["overlap"])
    hits={}
    for rid,ref in refs.items():
        n=len(ref["words"])-1
        hits[rid]=([matched(words,ref["words"][i+1:]) for i,(words,_) in enumerate(tapes[rid])] if rid in tapes
                   else [min(12,n-i) for i in range(n)])
        if rid in tapes:
            assert len(hits[rid])==n and sum(x>0 for x in hits[rid])==price["predictions"][str(rid)]["first_correct"]
            inspect_last(ref,tapes[rid],hits[rid],last["streams"][str(rid)],core,head,fee[1])
    event_logs={a["arm"]:a["events"] for a in records(OUT/"prices-actions.jsonl")}
    checked={}
    for label,offers,end,est,pref in panels:
        normalized="paid_guest" if label=="handback_paid_guest" else "dev"
        counts={}
        for policy,mode in (("split","split"),("mixed","overlap")):
            name=f"bounded/{policy}/reserve"
            run=price["service"][label][name]|dict(policy=policy,actions=event_logs[label+"/"+name])
            counts[policy]=check_service(normalized,{"online":[run]},offers,end,est,head,hits,all_prices[mode])
        checked[label]=dict(client_replays=counts)
        if not label.startswith("handback"):
            continue
        for mode in ("split","overlap"):
            key=label+"/"+mode
            result=check_panel(normalized+"_free_heads_terminal_only",price["bounds"][key],offers,end,
                               est,head,hits,all_prices[mode])
            for prefix,plans,clocks in reports:
                bands=price["draft_core_ns"] if prefix else None
                certs={tuple(c["group"]):c for c in clocks["panels"][key]}
                successes=[]
                for w in plans[key]:
                    if "actions" not in w:
                        continue
                    service_witness(w,offers,refs,tapes,end,pref,core,head,fee,mode,bands)
                    if not all(c["passed"] for c in w["clients"]):
                        continue
                    successes.append(w["group"])
                    c=certs[tuple(w["group"])]
                    net=network(w,offers,refs,tapes,end,pref,core,head,fee,bands)
                    a=c["minimum_overlap_ppm"]
                    certificate(net,a,0,"packets",c["feasible_clock_scaled_ns"])
                    if a:
                        certificate(net,a-1,0,"packets",reject=c["one_ppm_below"])
                    band_net=network(w,offers,refs,tapes,end,pref,core,head,fee,price["draft_core_ns"])
                    history=c["known_length_quotes"]
                    certificate(band_net,0 if mode=="split" else PPM,0,"packets",
                                clock=history["witness"] if history["feasible"] else None,
                                reject=None if history["feasible"] else history["witness"])
                    for alpha,charge,field in ((0 if mode=="split" else PPM,"packets","extra_per_packet_at_original_price"),
                                                (0 if mode=="split" else PPM,"long_packets","extra_per_unpriced_long_packet"),
                                                (PPM,"joint","extra_per_joint_at_full_overlap")):
                        v=c[field]
                        if v:
                            certificate(net,alpha,v["ns"],charge,v["feasible_clock_scaled_ns"])
                            certificate(net,alpha,v["ns"]+1,charge,reject=v["next_ns_rejection"])
                checked[label][prefix+mode]=dict(upper=result["upper"],cohorts=result["cohorts_checked"],
                                          certificates=result["group_certificates"],verified_routes=successes)
    controls=[r for r in records(MERGED) if r["kind"] in ("weight_control","native_prefix_control","future_control")]
    comparisons={}
    for r in controls:
        row=comparisons.setdefault(r["row"],{})
        if r["kind"]=="weight_control":
            row["merged_vs_unmerged_packed_ids"]=sum(a==b for a,b in zip(r["merged"],r["unmerged"],strict=True))
        if r["kind"]=="native_prefix_control":
            row["paid_kv_vs_cpu_kv_packed_ids"]=sum(a==b for a,b in zip(r["paid_snapshot"],r["cpu_context"],strict=True))
            row["packed_vs_author_single_ids"]=sum(a==b for a,b in zip(r["paid_snapshot"],r["paid_author_single"],strict=True))
    clock=json.loads((OUT/"merged-clock.json").read_bytes())
    assert clock["exit"]==0 and clock["musa_visible"]==clock["cuda_visible"]==""
    assert all(r["equal_prefix_kv_tensors"]==48 and r["equal_ids_and_confidences"] for r in controls
               if r["kind"]=="future_control")
    _,offers,end,_,pref=panels[0]
    late=late_requests(offers,end,pref,core,head,last,price["bounds"]["handback_paid_guest/overlap"]["largest_unexcluded"])
    with output.open("x") as f:
        json.dump(dict(complete_streams=len(tapes),anchors=sum(len(t) for t in tapes.values()),
                       censored={r:len(v["words"]) for r,v in refs.items() if not v["complete"]},
                       precision_controls=controls,matched_control_ids_out_of_12=comparisons,
                       checks=checked,late_isolated_controls=late),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
