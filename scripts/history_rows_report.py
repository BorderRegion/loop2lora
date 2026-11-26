"""Check sparse history interventions against the independent native, two- and three-pass anchors."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


VISIBLE=("recent","stride","prompt")


def compare(r,anchor):
    nll_diff=[x-y for x,y in zip(r["nll"],anchor["nll"],strict=True)]
    return dict(kl_diff=r["kl"]-anchor["kl"],max_nll_abs=max(map(abs,nll_diff)),
                mean_nll_diff=mean(nll_diff[1:]),different_top=sum(x!=y for x,y in zip(r["top"],anchor["top"],strict=True)))


def report(raw,control,checked):
    trace,ref,repeat=read(raw),read(control),read(checked)
    n=trace[0]["prefix"]//8
    if trace[0]["revision"]!=ref[0]["revision"] or 8*n!=ref[0]["prefix"]:
        raise ValueError("model or token budget changed")
    books={}
    winner=None
    pass_quarter=pass_half=pass_privileged=True
    for doc in (r for r in trace if r["kind"]=="document"):
        i=doc["i"]
        previous=next(r for r in ref if r["kind"]=="document" and r["i"]==i)
        if any(doc[k]!=previous[k] for k in ("name","char_offset","token_sha256","labels")):
            raise ValueError("different book or follow-up tokens")
        arms={r["arm"]:r for r in trace if r["kind"]=="arm" and r["i"]==i}
        complete=next(r for r in trace if r["kind"]=="document_complete" and r["i"]==i)
        if i==0:
            winner=min(VISIBLE,key=lambda s:arms[s+"_4"]["kl"])
        expected={"native","three","two",winner+"_2","future_4"}
        expected.update([s+"_4" for s in (VISIBLE if i==0 else (winner,))])
        if i==0:
            expected.add("one")
        if set(arms)!=expected or complete["winner"]!=winner or arms["native"]["first_replay_kl"]>.005:
            raise ValueError("changed controls, repetition decision or teacher")
        selections={r["arm"]:r for r in trace if r["kind"]=="selection" and r["i"]==i}
        if set(selections)!={k for k in arms if "_" in k}:
            raise ValueError("missing selected rows")
        target=arms["native"]
        result={}
        for name,r in arms.items():
            if any(len(r[k])!=len(doc["labels"]) for k in ("nll","top","token_kl")):
                raise ValueError("missing prediction")
            kl=mean(r["token_kl"][1:])
            ne=mean(a-b for a,b in zip(r["nll"][1:],target["nll"][1:],strict=True))
            if abs(kl-r["kl"])>1e-5 or abs(ne-r["nll_excess"])>1e-5:
                raise ValueError("aggregation mismatch")
            entry=dict(kl=kl,nll_excess=ne,first_kl=r["token_kl"][0],top_matches=sum(
                a==b for a,b in zip(r["top"][1:],target["top"][1:],strict=True)))
            if name in ("native","three","two"):
                anchor=next(a for a in ref if a["kind"]=="arm" and a["i"]==i and a["arm"]==name)
                entry["initial_vs_E064"]=compare(r,anchor)
            if name in selections:
                row=selections[name]
                index=set(row["blocks"])
                if (sorted(index)!=row["blocks"] or len(index)!=n//int(name.split("_")[1]) or
                    min(index)<0 or max(index)>=n or not {0,1,*range(n-32,n)}<=index):
                    raise ValueError("incorrect address budget")
                if any(not 0<=v<=1.00001 for v in row["coverage"].values()):
                    raise ValueError("invalid attention coverage")
                entry["coverage"]=row["coverage"]
                entry["overlap_with_future_fraction"]=len(index.intersection(selections["future_4"]["blocks"]))/len(index)
            result[name]=entry
        def quality(name):
            return result[name]["kl"]<=.02 and result[name]["nll_excess"]<=.05
        pass_quarter&=quality(winner+"_4")
        pass_half&=(quality(winner+"_2") and result[winner+"_2"]["kl"]<=.75*result["two"]["kl"])
        pass_privileged&=quality("future_4")
        books[doc["name"]]=dict(arms=result,seconds=complete["seconds"])
    if (trace[-1]["kind"]!="complete" or trace[-1]["seconds"]>245 or
        len(books)!=(1 if next(iter(books.values()))["seconds"]>145 else 2)):
        raise ValueError("resource protocol mismatch")
    total=trace[-1]["seconds"]+repeat[-1]["seconds"]
    if (repeat[0]["revision"]!=trace[0]["revision"] or repeat[0]["initial_s"]!=trace[-1]["seconds"] or
        repeat[-1]["kind"]!="complete" or total>245):
        raise ValueError("incorrect cumulative recovery budget")
    name=next(iter(books))
    if repeat[0]["name"]!=name or repeat[0]["winner"]!=winner+"_4":
        raise ValueError("incorrect replay")
    difference=next(r["changed_blocks_by_layer"] for r in repeat if r["kind"]=="directory")
    if len(difference)!=24 or any(set(changed)-{n-1} for changed in difference):
        raise ValueError("directory changed outside the last prompt block")
    corrections={}
    for r in (r for r in repeat if r["kind"]=="arm"):
        arm=r["arm"]
        initial=next(t for t in trace if t["kind"]=="arm" and t["i"]==0 and t["arm"]==arm)
        result=dict(kl=r["kl"],nll_excess=r["nll_excess"],vs_initial=compare(r,initial))
        if arm in ("native","three"):
            anchor=next(t for t in ref if t["kind"]=="arm" and t["i"]==0 and t["arm"]==arm)
            result["vs_E064"]=compare(r,anchor)
            result["matches_E064"]=(abs(result["vs_E064"]["kl_diff"])<=.001 and result["vs_E064"]["max_nll_abs"]<=.02)
        corrections[arm]=result
    if not {"native",winner+"_4"}<=corrections.keys():
        raise ValueError("incomplete directory check")
    return dict(revision=trace[0]["revision"],books=books,winner=winner,quarter_pass=pass_quarter,
                half_pass=pass_half,privileged_quarter_pass=pass_privileged,initial_seconds=trace[-1]["seconds"],
                replay_seconds=repeat[-1]["seconds"],total_seconds=total,changed_directory_layers=sum(map(bool,difference)),
                corrected_first_book=corrections)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","control","checked"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
