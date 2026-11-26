"""Audit the full-history substitutions, output metrics and prespecified stop conditions."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(raw, reference):
    data, prior = read(raw),read(reference)
    s = data[0]
    conditional = "anchors" in s
    if s["revision"]!=prior[0]["revision"] or s["prefix"]!=prior[0]["prefix"]:
        raise ValueError("mismatched model")
    old = {(r["i"],r["arm"]):r for r in prior if r["kind"]=="arm"}
    names = {r["i"]:r for r in prior if r["kind"]=="document"}
    books = {}
    for doc in (r for r in data if r["kind"]=="document"):
        i = doc["i"]
        ctrl = names[i]
        if doc["token_sha256"]!=ctrl["token_sha256"] or doc["labels"]!=ctrl["labels"] or doc["name"]!=ctrl["name"]:
            raise ValueError("different test trajectory")
        expected_blocks = ctrl["blocks"] if conditional else old[i,"fixed"]["refresh"]["block_ids"]
        if doc["blocks"]!=expected_blocks or len(set(doc["blocks"]))!=128:
            raise ValueError("different selected addresses")
        if conditional and doc["anchor_blocks"]!=doc["blocks"][3::8]:
            raise ValueError("different anchor locations")
        raw_arms = {r["arm"]:r for r in data if r["kind"]=="arm" and r["i"]==i}
        teacher = raw_arms["native"]
        result = {}
        for arm,row in raw_arms.items():
            if (len(row["token_kl"])!=64 or abs(mean(row["token_kl"][1:])-row["kl"])>1e-7
                 or abs(mean(a-b for a,b in zip(row["nll"][1:],teacher["nll"][1:],strict=True))-row["nll_excess"])>1e-6):
                raise ValueError("inconsistent mean over the 63 aligned words")
            controls = {"native":"native", "paid":"paid" if conditional else "fixed"}
            if not conditional:
                controls["full_third"]="three"
            if arm in controls:
                other = old[i,controls[arm]]
                if (row["top"]!=other["top"] or abs(row["kl"]-other["kl"])>.001 or
                        max(abs(a-b) for a,b in zip(row["nll"],other["nll"],strict=True))>.02):
                    raise ValueError("published control did not reproduce")
            result[arm]=dict(kl=row["kl"],nll_excess=row["nll_excess"],
                             quality=row["kl"]<=.02 and row["nll_excess"]<=.05,
                             top_matches=sum(a==b for a,b in zip(row["top"][1:],teacher["top"][1:],strict=True)))
        book={"arms":result}
        if conditional:
            oracle = result["exact4"]
            book["accurate_fourth_on_paid_gate"] = oracle["quality"] and oracle["kl"]<=.8*result["paid"]["kl"]
            book["accurate_fourth_on_exact_third_kl"] = old[i,"selected_both_depths"]["kl"]
            book["margin_to_kl_limit"] = .02-oracle["kl"]
            if book["accurate_fourth_on_paid_gate"]:
                slim = result["transfer"]
                book["transfer_gate"] = slim["quality"] and slim["kl"]<=.8*result["anchors"]["kl"]
            elif set(result)!={"native","paid","exact4"}:
                raise ValueError("continued after failed exact-fourth test")
        else:
            p,o,t,f,d = [result[k]["kl"] for k in ("paid","omitted_exact","selected_exact","full_third","selected_both_depths")]
            book.update(on_paid_fix_selected=p-t,on_paid_fix_omitted=p-o,on_exact_omitted_fix_selected=o-f,
                        on_exact_selected_fix_omitted=t-f,interaction=p-t-o+f,
                        fraction_of_gap_closed_fixing_omitted=(p-o)/(p-f),extra_fourth_reduction=t-d)
        books[doc["name"]]=book
    return dict(revision=s["revision"],books=books,complete=data[-1])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("reference",type=Path)
    args=parser.parse_args()
    print(json.dumps(report(args.raw,args.reference),indent=2,allow_nan=False))
