"""Recompute the two-by-two effects against the same full-depth teacher predictions."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read
from transport_decode_report import paired, verify_control


def report(raw, core, cuts, wide):
    measured,native,prior,sparse=map(read,(raw,core,cuts,wide))
    revision=measured[0]["revision"]
    if any(r[0]["revision"]!=revision for r in (native,prior,sparse)):
        raise ValueError("different teacher")
    books={}
    for doc in (r for r in measured if r["kind"]=="document"):
        i=doc["i"]
        for ref in (native,prior,sparse):
            refdoc=next(r for r in ref if r["kind"]=="document" and r["i"]==i)
            if refdoc["token_sha256"]!=doc["token_sha256"]:
                raise ValueError("different document")
        teacher=paired(native,i,"full4")
        baseline=paired(sparse,i,"shared4096")
        strong=[r for r in prior if r["kind"]=="token" and (r["i"],r["p"])==(i,0)]
        if [r["j"] for r in teacher]!=list(range(63)):
            raise ValueError("incomplete reference")
        scores,rows={},{}
        for arm in measured[0]["arms"]:
            samples=paired(measured,i,arm)
            if [(r["j"],r["label"]) for r in samples]!=[(r["j"],r["label"]) for r in teacher]:
                raise ValueError("different target positions")
            rows[arm]=samples
            if arm=="wide_own":
                for r,s in zip(samples,strong,strict=True):
                    verify_control(r,s)
            sequence=samples[::-1] if arm.endswith("teacher") else samples
            ms=median(r["ms"] for r in sequence[7:])
            kl,nll=mean(r["kl"] for r in samples),mean(r["nll"] for r in samples)
            saved=next(r for r in measured if r["kind"]=="arm_complete" and r["i"]==i and r["arm"]==arm)
            if (ms,kl,nll)!=(saved["median_ms"],saved["kl"],saved["nll"]):
                raise ValueError("mismatched arm average")
            scores[arm]=dict(kl=kl,nll_excess=nll-mean(r["nll"] for r in teacher),
                             top_matches=sum(r["top"]==t["top"] for r,t in zip(samples,teacher,strict=True)),
                             median_ms=ms,deployable=arm.endswith("own"))
            if arm.endswith("own"):
                scores[arm].update(speed_over_dense=median(r["ms"] for r in teacher[7:])/ms,
                                   speed_over_wide=median(r["ms"] for r in baseline[7:])/ms)
        for mode in ("wide","full"):
            verify_control(rows[mode+"_own"][0],rows[mode+"_teacher"][0])
        ds=scores["wide_teacher"]["kl"]-scores["full_teacher"]["kl"]
        dh=scores["full_own"]["kl"]-scores["full_teacher"]["kl"]
        interaction=scores["wide_own"]["kl"]-scores["full_teacher"]["kl"]-ds-dh
        books[doc["name"]]=dict(arms=scores,missing_current_depth=scores["full_teacher"]["kl"],
                                sparsity_at_teacher_history=ds,history_at_full_read=dh,
                                interaction=interaction,history_at_sparse_read=dh+interaction)
    times=[r["seconds"] for r in measured if r["kind"]=="document_complete"]
    if len(times)!=len(books) or (len(times)==1 and times[0]<=85) or measured[-1]["seconds"]>165:
        raise ValueError("invalid resource stop")
    decisions=[]
    if len(books)==2:
        if all(b["missing_current_depth"]>.025 for b in books.values()):
            decisions.append("current_depth")
        if all(b["sparsity_at_teacher_history"]>=.01 and b["sparsity_at_teacher_history"]>b["history_at_full_read"] for b in books.values()):
            decisions.append("sparse_read")
        if all(b["history_at_full_read"]>=.01 and b["history_at_full_read"]>b["sparsity_at_teacher_history"] for b in books.values()):
            decisions.append("history_write")
    return dict(revision=revision,books=books,registered_decisions=decisions,book_seconds=times,total_seconds=measured[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","core","cuts","wide"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
