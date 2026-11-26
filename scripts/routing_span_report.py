"""Verify complete causal sites and compare projected read errors to equal-budget baselines."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean


def relative(rows,methods):
    base = sum(r["errors"]["anchor"]["wo_error_sq"] for r in rows)
    energy = sum(r["output_energy"] for r in rows)
    result = {}
    for name in methods:
        error = sum(r["errors"][name]["wo_error_sq"] for r in rows)
        result[name] = dict(relative_to_first_head=error/base,error_fraction_of_output=error/energy,
                            retained_mass=mean(r["errors"][name]["mass"] for r in rows))
    ratios = {name:mean(v for r in rows for v in r["r2"][name]) for name in rows[0]["r2"]}
    return dict(methods=result,r2=ratios)


def summarize(path,reference):
    raw = [json.loads(s) for s in path.read_text().splitlines()]
    ref = [json.loads(s) for s in reference.read_text().splitlines()]
    setup = raw[0]
    if raw[-1]["kind"]!="complete" or ref[-1]["kind"]!="complete" or setup["revision"]!=ref[0]["revision"]:
        raise ValueError("incomplete or changed reference")
    documents = {r["i"]:r for r in raw if r["kind"]=="document"}
    desc = {r["name"]:r for r in ref if r["kind"]=="document"}
    complete = {r["i"]:r for r in raw if r["kind"]=="document_complete"}
    books = {}
    if not documents or documents.keys()!=complete.keys():
        raise ValueError("no finished documents")
    for i,d in documents.items():
        if d["token_sha256"]!=desc[d["name"]]["token_sha256"] or complete[i]["checked_tokens"]!=63:
            raise ValueError("reference or number of decode tokens differs")
        sites = [s for s in raw if s["kind"]=="site" and s["i"]==i]
        expected = product(setup["steps"],setup["layers"],setup["depths"])
        if sorted((s["j"],s["layer"],s["depth"]) for s in sites)!=sorted(expected):
            raise ValueError("missing or duplicate site")
        for site in sites:
            if (site["output_energy"]<=0 or set(site["errors"])!=set(setup["methods"])
                    or any(e["wo_error_sq"]<0 or not 0<=e["mass"]<=1.00001 for e in site["errors"].values())
                    or any(len(r)!=setup["heads"] for r in site["r2"].values())
                    or any(b+1e-7<a for a,b in zip(site["r2"]["univariate"],site["r2"]["full_fit"]))):
                raise ValueError("invalid output or projection")
        book = relative(sites,setup["methods"])
        book["by_depth"] = {depth:relative([s for s in sites if s["depth"]==depth],setup["methods"])
                            for depth in setup["depths"]}
        books[d["name"]] = book
    return dict(revision=setup["revision"],seconds=raw[-1]["seconds"],books=books)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("reference",type=Path)
    args=p.parse_args()
    print(json.dumps(summarize(args.path,args.reference),indent=2))
