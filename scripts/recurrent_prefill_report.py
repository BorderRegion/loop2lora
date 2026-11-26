"""Check measured prefill latency, allocated prompt KV and the quality-matched ordinary frontier."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read


GROUND=("native","two","three","cut10","cut12")
CANDIDATES=("spread","ffn","half","all")


def report(raw, control):
    run, other=read(raw),read(control)
    if run[0]["revision"]!=other[0]["revision"] or not run[0]["address_check"]:
        raise ValueError("incompatible model or invalid cache mapping")
    docs={r["name"]:r for r in other if r["kind"]=="document"}
    decision=next(r for r in run if r["kind"]=="decision")
    prefix=run[0]["prefix"]
    books={}
    for doc in (r for r in run if r["kind"]=="document"):
        i=doc["i"]
        old=docs[doc["name"]]
        if old["token_sha256"]!=doc["token_sha256"] or old["char_offset"]!=doc["char_offset"]:
            raise ValueError("different prompts")
        paths={r["arm"]:r for r in run if r["kind"]=="arm" and r["i"]==i}
        if list(paths)!=doc["arms"] or (i and doc["arms"]!=decision["second"]):
            raise ValueError("different comparison")
        n=len(doc["labels"])-1
        native=paths["native"]
        if n!=63 or native["first_replay_kl"]>.005:
            raise ValueError("missing full request control")
        arms={}
        for a,r in paths.items():
            if len(r["top"])!=n+1 or len(r["nll"])!=n+1 or len(r["ms"])!=n:
                raise ValueError("missing output")
            kl=mean(r["token_kl"][1:])
            excess=mean(v-w for v,w in zip(r["nll"][1:],native["nll"][1:],strict=True))
            predicted=sum(r[k] for k in ("build_s","first_s","directory_s","decode_s"))-r["validation_only_s"]
            if abs(predicted-r["total_s"])>1e-5 or abs(kl-r["kl"])>1e-5 or abs(excess-r["nll_excess"])>1e-5:
                raise ValueError("timing or quality aggregation mismatch")
            unique={"native":96,"two":48,"cut10":59,"cut12":61}.get(a,72)
            cache=(unique*(prefix-1)+96*(n+2))*8192
            if r["cache_bytes"]!=cache:
                raise ValueError("persistent bytes differ from address geometry")
            if r["reference"] and (r["reference"]["kl_diff"]>.001 or r["reference"]["mean_nll_diff"]>.001):
                raise ValueError("previous ordinary decoder changed")
            steady=r["total_s"]-r["decode_s"]+n*median(r["ms"][7:])/1000
            arms[a]=dict(kl=kl,nll_excess=excess,top_matches=sum(x==y for x,y in zip(r["top"][1:],native["top"][1:],strict=True)),
                         first_kl=r["token_kl"][0],total_s=r["total_s"],steady_total_s=steady,
                         first_token_s=r["build_s"]+r["first_s"]-r["validation_only_s"],
                         cache_gib=cache/2**30,peak_gib=r["peak_bytes"]/2**30)
        quality=[a for a,x in arms.items() if x["kl"]<=.02 and x["nll_excess"]<=.05]
        best_plain=min((a for a in GROUND if a in quality),key=lambda a:arms[a]["total_s"])
        kept_time,kept_kl=[],[]
        for a,x in arms.items():
            x["vs_native"]=arms["native"]["total_s"]/x["total_s"]
            x["vs_native_steady"]=arms["native"]["steady_total_s"]/x["steady_total_s"]
            x["vs_best_plain_feasible"]=arms[best_plain]["total_s"]/x["total_s"]
            if a in CANDIDATES:
                allowed=[b for b in GROUND if arms[b]["total_s"]<=1.05*x["total_s"]]
                if allowed:
                    simple=min(allowed,key=lambda b:arms[b]["kl"])
                    x["best_plain_at_cost"]=simple
                    x["kl_gain_at_cost"]=1-x["kl"]/arms[simple]["kl"] if arms[simple]["kl"]>0 else None
                    if x["kl_gain_at_cost"] is not None and x["kl_gain_at_cost"]>=.25:
                        kept_kl.append(a)
                if a in quality and x["vs_native"]>=1.3 and x["vs_best_plain_feasible"]>=1.1:
                    kept_time.append(a)
        seconds=next(r["seconds"] for r in run if r["kind"]=="document_complete" and r["i"]==i)
        if i==0:
            options=[a for a in CANDIDATES if a in quality]
            choose=[min(CANDIDATES,key=lambda a:arms[a]["kl"])]
            if options:
                choose.append(min(options,key=lambda a:arms[a]["total_s"]))
            expected=["native","three","cut12",*dict.fromkeys(choose),"cut10","two"]
            if decision["second"]!=expected or decision["stop"]!=(seconds>185):
                raise ValueError("wrong replication choice")
        floor=paths["two"]["build_s"]+min(r["directory_s"]+r["decode_s"] for r in paths.values())
        books[doc["name"]]=dict(arms=arms,fastest_quality_matched_plain=best_plain,quality_eligible=quality,
                                time_eligible=kept_time,quality_at_cost_eligible=kept_kl,seconds=seconds,
                                two_pass_cost_floor_s=floor,plain_relative_to_floor=arms[best_plain]["total_s"]/floor)
    if len(books)!=(1 if decision["stop"] else 2) or run[-1]["seconds"]>325:
        raise ValueError("resource protocol mismatch")
    return dict(revision=run[0]["revision"],books=books,decision=decision,seconds=run[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","control"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
