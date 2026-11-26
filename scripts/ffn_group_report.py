"""Recheck the paired Huginn group selection panel from its per-position outputs."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(path, panel, baseline):
    rows = read(path)
    setup, end = rows[0], rows[-1]
    if end["kind"]!="complete" or setup["panel_sha256"]!=hashlib.sha256(panel.read_bytes()).hexdigest():
        raise ValueError("incomplete or mismatched panel")
    docs = {r["i"]:r for r in read(panel) if r.get("partition")=="evaluation"}
    controls = {(r["i"],r["arm"]):r for r in read(baseline) if r["kind"]=="article"}
    current = {r["i"]:r for r in rows if r["kind"]=="document"}
    if list(current) != sorted(docs)[:end["documents"]] or len(current) not in (4,16):
        raise ValueError("unexpected held-out split")
    arms = {name:[] for name in ("native11","native14","native15","native16","group32","group1")}
    energies = {1:[],32:[]}
    for i,doc in current.items():
        if any(doc[k]!=docs[i][k] for k in ("article","sha256","offset")) or len(doc["labels"])!=96:
            raise ValueError("article identity differs")
        block = {r["arm"]:r for r in rows if r["kind"]=="arm" and r["i"]==i}
        if set(block)!=set(arms):
            raise ValueError("missing intervention")
        for name,row in block.items():
            for k in ("kl","nll","top"):
                if len(row["top" if k=="top" else "token_"+k])!=96:
                    raise ValueError("missing score")
            matched = mean(x==y for x,y in zip(row["top"],block["native16"]["top"],strict=True))
            if (abs(row["kl"]-mean(row["token_kl"]))>1e-6 or abs(row["nll"]-mean(row["token_nll"]))>1e-6 or
                    not isclose(row["top1"],matched,abs_tol=1e-6)):
                raise ValueError("inconsistent position mean")
            arms[name].append(row)
        if any(abs(block["native11"][k]-controls[i,"native11"][k])>1e-5 for k in ("kl","nll","top1")):
            raise ValueError("native11 differs from E004")
        for group in (1,32):
            sample = [r for r in rows if r["kind"]=="retained" and r["group"]==group and r["i"]==i]
            if len(sample)!=1:
                raise ValueError("missing selection trace")
            visits = sample[0]["visits"]
            expected = [(t,l) for t in range(1,17) if t not in setup["anchors"] for l in range(4)]
            if [(t,l) for t,l,_,_ in visits]!=expected or any(not 0<=a<=b for _,_,a,b in visits):
                raise ValueError("unexpected selected energy")
            energies[group].extend(visits)
    metrics = {name:{k:mean(r[k] for r in rs) for k in ("kl","nll","top1")} for name,rs in arms.items()}
    def gate(name):
        n = metrics["native14"]
        return metrics[name]["kl"]<=n["kl"] and metrics[name]["nll"]<=n["nll"]+.03
    first = next(r for r in rows if r["kind"]=="gate")
    if len(current)==4 and (gate("group32")!=first["passed"] or not end["reason"]):
        raise ValueError("invalid stopping decision")
    return dict(setup=setup,documents=len(current),positions=96*len(current),metrics=metrics,
                relative_to_native14_kl={g:metrics[g]["kl"]/metrics["native14"]["kl"] for g in ("group1","group32")},
                retained_weighted_energy={g:sum(x[2] for x in rs)/sum(x[3] for x in rs) for g,rs in energies.items()},
                gated_group32=gate("group32"),unstructured_diagnostic_meets_native14=gate("group1"),
                first_gate=first,stop=end)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("path","panel","baseline"):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.path,args.panel,args.baseline),indent=2))
