"""Recompute complete-request SLOs and identify measured blocking prefills on the actual open service clock."""

import argparse
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path


def quantiles(values):
    ordered=sorted(values)
    return {key:ordered[ceil(len(ordered)*q/100)-1] if ordered else None for key,q in (("p50",50),("p95",95))}


def panel(path,manifest,manifest_sha):
    raw=path.read_bytes()
    records=[json.loads(s) for s in raw.splitlines()]
    header=records[0]
    if header["manifest_sha256"]!=manifest_sha or header.get("smoke"):
        raise ValueError("unexpected source for workload report")
    family=header["model"]
    observed=header.get("slots") is not None
    default_eos=header.get("eos",next((r["eos"] for r in records if r["kind"]=="warmup" and "eos" in r),None))
    windows=[]
    for q in header["quarters"]:
        original={r["row"]:r for r in manifest["requests"] if r["quarter"]==q}
        rows=[r for r in records if r.get("quarter")==q]
        arrive={r["row"]:r for r in rows if r["kind"]=="arrival"}
        reject={r["row"]:r for r in rows if r["kind"]=="rejected"}
        served={r["row"]:r for r in rows if r["kind"]=="served"}
        admitted={r["row"]:r for r in rows if r["kind"]=="admitted"}
        audits={r["row"]:r for r in rows if r["kind"]=="audit"}
        window=next((r for r in rows if r["kind"]=="window"),None)
        if set(reject)&set(served) or not (set(reject)|set(served))<=arrive.keys():
            raise ValueError("request has contradictory terminal records")
        if window and (set(reject)|set(served)!=original.keys() or len(arrive)!=48):
            raise ValueError("completed window omitted arrivals")
        segments={}
        for rid,begin in admitted.items():
            if rid not in served:
                continue
            start=begin["start_ns"]
            end=served[rid]["deliveries_ns"][0]
            segments[rid]=[]
            for y in (r for r in rows if r["kind"]=="prefill_yield" and r["row"]==rid):
                if not start<=y["start_ns"]<=y["end_ns"]<=end or y["visits"]<1:
                    raise ValueError("invalid prefill preemption interval")
                segments[rid].append((start,y["start_ns"]))
                start=y["end_ns"]
            segments[rid].append((start,end))
        blocked={}
        gaps=[]
        ttfts=[]
        clients=[]
        for rid,r in served.items():
            source=original[rid]
            clocks=r["deliveries_ns"]
            if not clocks or len(clocks)!=len(r["words"]) or clocks!=sorted(clocks):
                raise ValueError("invalid client deliveries")
            if len(clocks)>source["output_budget"] or (observed and not audits.get(rid,{}).get("matched")):
                raise ValueError("missing canonical complete-request verification")
            eos=r.get("eos",default_eos)
            stops=set(eos) if isinstance(eos,list) else {eos}
            if any(word in stops for word in r["words"][:-1]):
                raise ValueError("request delivered a token after EOS")
            if len(clocks)<source["output_budget"] and r["words"][-1] not in stops:
                raise ValueError("native request ended early without EOS")
            local=[b-a for a,b in zip(clocks,clocks[1:])]
            limit=r["itl_limit_ns"]
            ttft_ok=clocks[0]<=r["ttft_due_ns"]
            ok=ttft_ok and max(local,default=0)<=limit
            if ok!=r["slo_pass"] or r["external_ns"]!=arrive[rid]["external_ns"]:
                raise ValueError("clock disagrees with recorded SLO decision")
            barriers=[]
            for other,spans in segments.items():
                if rid==other:
                    continue
                for start,end in spans:
                    if end-start>limit and clocks[0]<=start and end<=clocks[-1]:
                        if any(start<x<end for x in clocks):
                            raise ValueError("delivery occurred inside supposedly blocking prefill")
                        barriers.append(dict(other=other,start_ns=start,end_ns=end,duration_ns=end-start))
            if barriers:
                blocked[rid]=barriers
            ttft=clocks[0]-r["external_ns"]
            ttfts.append(ttft)
            gaps.extend(local)
            clients.append(dict(row=rid,depth=source[family+"_depth"],slo=source["slo"],mode=source["mode"],
                                original_budget=source["output_budget"],delivered=len(clocks),ttft_ns=ttft,
                                ttft_pass=ttft_ok,max_itl_ns=max(local,default=0),itl_limit_ns=limit,
                                overlong_gaps=sum(x>limit for x in local),on_time=ok))
        passed=sum(c["on_time"] for c in clients)
        if window and (passed!=window["fully_on_time"] or len(clients)!=window["admitted"]):
            raise ValueError("whole-request count differs from raw service")
        scale=header.get("scale",header.get("time_scale"))
        span=max(v["arrival_100ns"] for v in original.values())*100*scale
        if window and span!=window["offered_span_ns"]:
            raise ValueError("arrival span changed with service speed")
        rejected_groups=Counter((original[r][family+"_depth"],original[r]["slo"],original[r]["mode"]) for r in reject)
        excluded={c["row"] for c in clients if not c["ttft_pass"]}|set(blocked)
        windows.append(dict(quarter=q,complete=bool(window),offered=len(original),recorded_arrivals=len(arrive),
                            fully_on_time=passed if window else None,goodput_req_s=passed*1e9/span if window else None,
                            drain_ns=window["drain_from_first_ns"] if window else None,clients=clients,
                            reject_reasons=dict(Counter(r["reason"] for r in reject.values())),
                            rejected_groups=[[*key,n] for key,n in sorted(rejected_groups.items())],
                            ttft_ns=quantiles(ttfts),itl_ns=quantiles(gaps),blocking_prefills=blocked,
                            fixed_admissions_first_deliveries_and_crossings_upper=(
                                len(clients)-len(excluded) if observed and window else None),
                            admissions=sorted(served),decode_tick_occupancy=dict(Counter(
                                len(r["work"]) for r in rows if r["kind"]=="tick"))))
    return dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest(),model=family,windows=windows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    args=p.parse_args()
    raw=args.manifest.read_bytes()
    panels=[panel(path,json.loads(raw),hashlib.sha256(raw).hexdigest()) for path in args.logs]
    with args.output.open("x") as out:
        json.dump(dict(scope="Actual offered windows. Conditional bounds freeze admissions, first deliveries, "
                             "blocking prefill intervals and clients that must span them. Other schedules may "
                             "change all of those; a partially recorded window has no reported goodput.",
                       panels=panels),out,allow_nan=False,separators=(",",":"))
        out.write("\n")
