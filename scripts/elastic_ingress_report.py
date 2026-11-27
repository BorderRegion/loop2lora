"""Verify the real ingress decisions, client deadlines, native references and cold/warm controls."""

import argparse
from bisect import bisect_right
import json
from math import ceil
from pathlib import Path
from statistics import median

from elastic_block_report import read_log, sha
from elastic_ingress_credit import CAPACITY, available_ns, choose


def summary(xs):
    s=sorted(xs)
    return dict(min_ns=s[0],p50_ns=median(s),p95_ns=s[ceil(.95*len(s))-1],max_ns=s[-1])


def earliest_smooth(ready, limit):
    """Componentwise earliest release times with all later real words kept within the ITL."""
    best=list(ready)
    for i in range(len(best)-2,-1,-1):
        best[i]=max(ready[i], best[i+1]-limit)
    return best


def paid_checks(raw, audit, base, manifest):
    assert raw[-1]["kind"]==audit[-1]["kind"]==base[-1]["kind"]=="complete"
    assert raw[0]["manifest_sha256"]==audit[0]["manifest_sha256"]==base[0]["manifest_sha256"]==sha(manifest)
    assert all(raw[0][key]==audit[0][key] for key in ("tokens_sha256","model_revision","torch","torch_musa"))
    offers={r["row"]:r for r in raw if r["kind"]=="arrival"}
    clients={r["row"]:r for r in raw if r["kind"]=="served"}
    window=next(r for r in raw if r["kind"]=="window")
    split=next(r for r in raw if r["kind"]=="interrupt")
    saved=next(r for r in raw if r["kind"]=="snapshot")
    assert saved["sha256"]==next(r["sha256"] for r in audit if r["kind"]=="restored")
    checks={r["row"]:r for r in audit if r["kind"]=="audit"}
    original={r["row"]:r for r in base if r["kind"]=="served"}
    orig_offer={r["row"]:r for r in base if r["kind"]=="arrival"}
    original_anchor=original[14119]
    origin=original_anchor["external_ns"]
    admitted=next(r for r in raw if r["kind"]=="incumbent_start")
    assert admitted["actual_ns"]>=admitted["prior_busy_ns"]==original_anchor["start_ns"]-origin
    assert set(offers)==set(range(14119,14131))==set(clients)|set(window["rejected"])
    assert len(clients)+len(window["rejected"])==window["arrivals"]==len(offers)
    assert all(o["external_ns"]==orig_offer[r]["external_ns"]-origin and
               o["due_ns"]==orig_offer[r]["ttft_due_ns"]-origin for r,o in offers.items())
    assert set(checks)==set(clients)=={s["row"] for s in saved["outputs"]}
    for s in saved["outputs"]:
        c=checks[s["row"]]
        assert c["word_match"] and c["all_suffix_logits_match"] and c["all_suffix_kv_match"]
        assert c["kv_sha"]==s["suffix_kv_sha"] and c["first_logits_sha"]==s["first_logits_sha"]
        assert s["words"]==clients[s["row"]]["words"] and len(s["words"])==c["words"]==len(s["suffix_logits_sha"])+1
    anchor=clients[14119]
    lanes=[]
    for rid,c in clients.items():
        o=offers[rid]
        ready,times=c["ready_ns"],c["delivered_ns"]
        assert len(ready)==len(times)==len(c["words"]) and times==sorted(times) and ready==sorted(ready)
        assert all(t>=r for t,r in zip(times,ready,strict=True))
        late=[i for i,(a,b) in enumerate(zip(times,times[1:]),1) if b-a>o["itl_ns"]]
        passed=times[0]<=o["due_ns"] and not late
        assert passed==c["slo_pass"]
        gaps=[t-s for s,t in zip(times,times[1:])]
        waiting=[t-r for t,r in zip(times,ready,strict=True)]
        earliest=earliest_smooth(ready,o["itl_ns"])
        minimum_delay=[t-r for t,r in zip(earliest,ready,strict=True)]
        if not late:
            assert all(a<=b for a,b in zip(earliest,times,strict=True))
        lanes.append(dict(row=rid,count=len(times),first_delay_ns=times[0]-o["external_ns"],
                          first_limit_ns=o["due_ns"]-o["external_ns"],itl_limit_ns=o["itl_ns"],late_itls=late,
                          passed=passed,ready_gaps=summary([t-s for s,t in zip(ready,ready[1:])]),
                          delivered_gaps=summary(gaps),queue_delay=summary(waiting),
                          maximum_ready_minus_delivered=max(i+1-bisect_right(times,r) for i,r in enumerate(ready)),
                          words_deferred_by_more_than_one_itl=sum(v>o["itl_ns"] for v in waiting),
                          earliest_itl_schedule=dict(first_within_ttft=earliest[0]<=o["due_ns"],
                                    first_can_be_immediate=earliest[0]==ready[0],delay=summary(minimum_delay),
                                    number_necessarily_held=sum(t>0 for t in minimum_delay),
                                    least_ready_stock=max(i+1-bisect_right(earliest,r) for i,r in enumerate(ready))),
                          elapsed_to_last_ns=times[-1]-o["external_ns"]))
    decisions=window["decisions"]
    assert CAPACITY==window["cap"]
    for d in decisions:
        now=d["now_ns"]
        sent=bisect_right(anchor["delivered_ns"],now)
        assert d["word"]==bisect_right(anchor["ready_ns"],now)
        assert d["last_ns"]==anchor["delivered_ns"][sent-1] and d["queued"]==d["word"]-sent<=CAPACITY
        assert d["credit_ns"]==available_ns(d["last_ns"],d["queued"],window["pace_ns"],now,window["resume_ns"])
        pool=[dict(row=rid,arrival=offers[rid]["external_ns"],due=offers[rid]["due_ns"],
                   prefill=offers[rid]["prefill_estimate_ns"],whole=offers[rid]["work_estimate_ns"]) for rid in d["offered"]]
        assert all(offers[o["row"]]["observed_ns"]<=now<=o["due"] for o in pool)
        selected=choose(pool,now,d["credit_ns"])
        assert d["chosen"]==(selected["row"] if selected else None)
    winners=[d for d in decisions if d["chosen"] is not None]
    assert len(winners)==1 and winners[0]["chosen"]==split["row"] and winners[0]["queued"]==split["queued"]
    guest=clients[split["row"]]
    due=offers[split["row"]]["due_ns"]
    start,finish=split["start_ns"],split["end_ns"]
    assert start>=winners[0]["now_ns"] and finish>=guest["delivered_ns"][-1]
    assert anchor["ready_ns"][split["word"]-1]<=start<finish<anchor["ready_ns"][split["word"]]
    origin_start=offers[split["row"]]["external_ns"]
    service=guest["ready_ns"][0]-start
    spent=sorted(r for r in original if r in offers)
    return dict(originally_served=spent,old_pass=sum(original[r]["slo_pass"] for r in spent),
                now_served=sorted(clients),new_pass=sum(c["passed"] for c in lanes),
                paid_handoff_ns=finish-start,queued_at_handoff=split["queued"],
                published_during_handoff=bisect_right(anchor["delivered_ns"],finish)-bisect_right(anchor["delivered_ns"],start),
                end_to_next_original_start_ns=original[14131]["start_ns"]-origin-window["drain_ns"],
                anchor_words_match_original=anchor["words"]==original_anchor["words"],
                original_anchor_ttft_ns=original_anchor["deliveries_ns"][0]-origin,
                original_anchor_service_to_first_ns=original_anchor["ttft_ns"],
                original_anchor_ttl_ns=original_anchor["deliveries_ns"][-1]-origin,
                both_would_pass_if_only_prefix_ns_at_most=due-start,
                guest_entry_wait_ns=start-origin_start,guest_compute_to_first_ns=service,
                saving_at_actual_entry_ns=max(0,guest["ready_ns"][0]-due),
                saving_even_at_arrival_ns=max(0,service-(due-origin_start)),
                later_guest_intervals_all_pass=all(b-a<=offers[split["row"]]["itl_ns"]
                                                  for a,b in zip(guest["delivered_ns"],guest["delivered_ns"][1:])),
                clients=lanes)


def history(base):
    # Paid comparisons only. Each used elastic_ouro_serve.prepare on the same native weights.
    paths=[Path(p) for p in ("evidence/210/hold-b2.jsonl","evidence/211/two-clients.jsonl",
                             "evidence/212/hold3-service.jsonl","evidence/213/hold3-service.jsonl",
                             "evidence/213/hold3-priced-tail.jsonl")]
    controls=[]
    matched=None
    for path in paths:
        data=read_log(path)
        assert data[-1]["kind"]=="complete"
        refs=[r for r in data if r["kind"]=="reference"]
        ref=next(r for r in refs if r["row"]==16116)
        prior=[r["row"] for r in refs[:refs.index(ref)] if r["mode"]=="sampling"]
        identity=(data[0]["manifest_sha256"],data[0]["model_revision"],data[0]["torch"],data[0]["torch_musa"],
                  ref["length"],ref["mode"],ref["seed"],ref["words"][:8],ref["logits"][:7], ref["kv"][:7])
        if matched is not None and identity!=matched:
            raise ValueError("paired controls differ on the verified prefix")
        matched=identity
        key=next(k for k in ("actual_prefill_ms","prefill_ms","native_prefill_ms") if k in ref)
        controls.append(dict(file=str(path),sha256=sha(path),prior_target_sampling_requests=prior,
                             prefill_ns=round(ref[key]*1e6)))
    first=[r["prefill_ns"] for r in controls if not r["prior_target_sampling_requests"]]
    later=[r["prefill_ns"] for r in controls if r["prior_target_sampling_requests"]]
    comp=[dict(row=r["row"],length=r["length"],service_to_first_ns=r["ttft_ns"])
          for r in base if r["kind"]=="served" and r["depth"]==8 and r["length"]<=512 and r["mode"]=="sampling"]
    return dict(matched_row=16116,depth=4,first_sampling=summary(first),previously_sampled=summary(later),
                observed_delta_ns_range=[min(first)-max(later),max(first)-min(later)],controls=controls,
                ordinary_warm_depth8_sampling_same_bin=comp,
                scope="Identical row 16116, seed, first eight words and seven logit/KV hashes; independent process histories. No warmed measurement of guest 14123.")


def saved_dispatches(manifest):
    names=("cdb-hold2","cdb-hold3","layered-cdb-hold2","uniform-open-hold2","margin-open-hold2","edf-stretch2")
    results=[]
    for name in names:
        path=Path("evidence/207")/("ouro-"+name+".jsonl")
        log=read_log(path)
        assert log[0]["manifest_sha256"]==sha(manifest) and log[-1]["kind"]=="complete"
        clients=[]
        for r in (x for x in log if x["kind"]=="served"):
            t,limit,due=r["deliveries_ns"],r["itl_limit_ns"],r["ttft_due_ns"]
            # Scheduling each release at due+i*limit witnesses sufficiency if all ready in time.
            deficit=max(time-(due+i*limit) for i,time in enumerate(t))
            clients.append(dict(row=r["row"],paid=r["slo_pass"],unlimited_buffer=deficit<=0,
                                largest_absolute_deadline_deficit_ns=max(deficit,0)))
        results.append(dict(file=str(path),sha256=sha(path),offered=sum(x["kind"]=="arrival" for x in log),
                            served=len(clients),paid=sum(c["paid"] for c in clients),
                            upper=sum(c["unlimited_buffer"] for c in clients),clients=clients))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    paths=[Path(p) for p in ("evidence/216/open.jsonl","evidence/216/audit.jsonl","evidence/207/ouro-edf-stretch2.jsonl")]
    raw,audit,base=map(read_log,paths)
    manifest=Path("evidence/207/trace-prompts.json")
    result=paid_checks(raw,audit,base,manifest)
    result["sampling_history"]=history(base)
    result["fixed_dispatch_unlimited_pacing"]=saved_dispatches(manifest)
    result["sources"]={str(p):sha(p) for p in paths}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
