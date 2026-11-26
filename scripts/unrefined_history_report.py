"""Verify the matched mixed-history controls and quantify changes in mass and content."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


BASE=("native","three","drop","true_mass","true_content","stale")
PREDICTED=("estimated_mass","estimated_joint")


def report(raw,reference,checked):
    trace,ref,old=read(raw),read(reference),read(checked)
    if trace[0]["revision"]!=ref[0]["revision"] or trace[0]["revision"]!=old[0]["revision"]:
        raise ValueError("different model")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    controls={(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    controls[(0,"stale")]=next(r for r in old if r["kind"]=="arm" and r["arm"]=="recent_4")
    decision=next(r for r in trace if r["kind"]=="decision")
    books={}
    survivors=set(PREDICTED)
    for doc in (r for r in trace if r["kind"]=="document"):
        i,name=doc["i"],doc["name"]
        if any(doc[k]!=docs[name][k] for k in ("labels","char_offset","token_sha256")) or len(doc["labels"])!=64:
            raise ValueError("different input")
        original={r["arm"]:r for r in trace if r["kind"]=="arm" and r["i"]==i}
        if list(original)!=doc["arms"] or doc["arms"]!=(decision["second"] if i else [*BASE,*PREDICTED]):
            raise ValueError("incorrect arms")
        target=original["native"]
        arms={}
        for arm,r in original.items():
            if any(len(r[k])!=64 for k in ("token_kl","nll","top")):
                raise ValueError("partial predictions")
            kl=mean(r["token_kl"][1:])
            excess=mean(x-y for x,y in zip(r["nll"][1:],target["nll"][1:],strict=True))
            if abs(kl-r["kl"])>1e-5 or abs(excess-r["nll_excess"])>1e-5:
                raise ValueError("incorrect quality summary")
            arms[arm]=dict(kl=kl,nll_excess=excess,first_kl=r["token_kl"][0],top_matches=sum(
                x==y for x,y in zip(r["top"][1:],target["top"][1:],strict=True)))
            if (i,arm) in controls:
                control=controls[i,arm]
                err=max(abs(x-y) for x,y in zip(r["nll"],control["nll"],strict=True))
                diff=abs(kl-control["kl"])
                if err>.02 or diff>.001:
                    raise ValueError("native or mixed control mismatch")
                arms[arm]["control_max_nll_abs"]=err
                arms[arm]["control_kl_abs"]=diff
        accepted={a for a in PREDICTED if a in arms and arms[a]["kl"]<=.02 and arms[a]["nll_excess"]<=.05}
        survivors.intersection_update(a for a in accepted if arms[a]["kl"]<=.8*arms["drop"]["kl"])
        mass=next(r for r in trace if r["kind"]=="mass" and r["i"]==i)
        layers=mass["by_depth_layer"]
        if len(layers)!=3 or any(len(depth)!=24 or any(len(l)!=5 or min(l)<0 or max(l)>1.00001 for l in depth) for depth in layers):
            raise ValueError("invalid probability observations")
        by_depth=[dict(zip(mass["columns"],map(mean,zip(*depth,strict=True)),strict=True)) for depth in layers]
        elapsed=next(r["seconds"] for r in trace if r["kind"]=="document_complete" and r["i"]==i)
        if not i:
            kept=list(PREDICTED) if len(accepted)==2 else [min(PREDICTED,key=lambda a:arms[a]["kl"])]
            if decision["second"]!=[*BASE,*kept] or decision["stop"]!=(elapsed>160):
                raise ValueError("unexpected replication")
        books[name]=dict(arms=arms,mass_by_depth=by_depth,seconds=elapsed)
    if trace[-1]["kind"]!="complete" or trace[-1]["seconds"]>310 or len(books)!=(1 if decision["stop"] else 2):
        raise ValueError("resource protocol mismatch")
    return dict(revision=trace[0]["revision"],books=books,qualified=sorted(survivors),
                decision=decision,seconds=trace[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference","checked"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
