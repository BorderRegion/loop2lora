"""Compare same-budget ordinary and within-block history reconstruction at the output."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


PLAIN=("recent_equal","sample_only","weighted")
FIT=("scalar","linear")


def report(raw,reference):
    trace,ref=read(raw),read(reference)
    n=trace[0]["prefix"]
    if trace[0]["revision"]!=ref[0]["revision"] or n!=ref[0]["prefix"] or trace[0]["deep_positions"]!=n//4+(n-n//4)//8:
        raise ValueError("model or true row budget changed")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    original={(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    decision=next(r for r in trace if r["kind"]=="decision")
    books={}
    strong=set(FIT)
    fallback=set(FIT)
    for doc in (r for r in trace if r["kind"]=="document"):
        i,name=doc["i"],doc["name"]
        if any(doc[k]!=docs[name][k] for k in ("labels","char_offset","token_sha256")):
            raise ValueError("different prompt")
        paths={a["arm"]:a for a in trace if a["kind"]=="arm" and a["i"]==i}
        expected=decision["second"] if i else ["native","three",*PLAIN,"true_mean","absolute",*FIT]
        if list(paths)!=expected or expected!=doc["arms"]:
            raise ValueError("incomplete intervention panel")
        calibrate=next(r["words"] for r in trace if r["kind"]=="calibration" and r["i"]==i)
        cut=n-(n//4-16)
        if calibrate!=8*len(range(cut,n-8,32)):
            raise ValueError("wrong calibration set")
        arms={}
        for a,r in paths.items():
            if len(doc["labels"])!=64 or any(len(r[k])!=64 for k in ("nll","top","token_kl")):
                raise ValueError("partial predictions")
            target=paths["native"]
            kl=mean(r["token_kl"][1:])
            ne=mean(x-y for x,y in zip(r["nll"][1:],target["nll"][1:],strict=True))
            if abs(kl-r["kl"])>1e-5 or abs(ne-r["nll_excess"])>1e-5:
                raise ValueError("incorrect quality")
            arms[a]=dict(kl=kl,nll_excess=ne,first_kl=r["token_kl"][0],top_matches=sum(
                x==y for x,y in zip(r["top"][1:],target["top"][1:],strict=True)))
            if a in ("native","three"):
                o=original[i,a]
                error=max(abs(x-y) for x,y in zip(r["nll"],o["nll"],strict=True))
                if error>.02 or abs(kl-o["kl"])>.001:
                    raise ValueError("unmatched control")
                arms[a]["control_max_nll_abs"]=error
        best_plain=min((a for a in PLAIN if a in arms),key=lambda a:arms[a]["kl"])
        best=min(("absolute",best_plain),key=lambda a:arms[a]["kl"])
        eligible=[]
        close=[]
        for a in FIT:
            if a not in arms:
                continue
            gain=1-arms[a]["kl"]/arms[best]["kl"]
            arms[a]["gain_vs_matched"]=gain
            if arms[a]["kl"]<=.02 and arms[a]["nll_excess"]<=.05 and gain>=.2:
                eligible.append(a)
            if arms[a]["kl"]<=.04 and gain>=.3:
                close.append(a)
        strong.intersection_update(eligible)
        fallback.intersection_update(close)
        elapsed=next(r["seconds"] for r in trace if r["kind"]=="document_complete" and r["i"]==i)
        if not i:
            chosen=[a for a in FIT if a in eligible or a in close]
            strict=[a for a in FIT if arms[a]["kl"]<=.02 and arms[a]["nll_excess"]<=.05]
            keep=list(dict.fromkeys([min(FIT,key=lambda a:arms[a]["kl"]),*chosen,*(strict if len(strict)==2 else [])]))
            expected=["native","three",*(PLAIN if chosen else (best_plain,)),"true_mean","absolute",*keep]
            if decision["second"]!=expected or decision["stop"]!=(elapsed>150):
                raise ValueError("wrong replication")
        books[name]=dict(arms=arms,best_control=best,seconds=elapsed)
    if trace[-1]["kind"]!="complete" or trace[-1]["seconds"]>280 or len(books)!=(1 if decision["stop"] else 2):
        raise ValueError("resource protocol mismatch")
    return dict(revision=trace[0]["revision"],books=books,qualified=sorted(strong),further_probe=sorted(fallback),
                decision=decision,seconds=trace[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
