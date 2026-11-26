"""Compare attention-mass upper bounds with actual next-token distribution recovery."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read
from transport_decode_report import paired


def report(raw, source, core):
    run, previous, native = map(read, (raw,source,core))
    if len({rows[0]["revision"] for rows in (run,previous,native)}) != 1:
        raise ValueError("different model")
    books = {}
    decision = next(r for r in run if r["kind"]=="decision")
    for doc in (r for r in run if r["kind"]=="document"):
        i = doc["i"]
        ref_doc = next(r for r in previous if r["kind"]=="document" and r["i"]==i)
        if doc["token_sha256"]!=ref_doc["token_sha256"]:
            raise ValueError("different texts")
        ref = paired(native,i,"full4")
        refs = {a:mean(r["kl"] for r in paired(previous,i,a)) for a in ("wide_teacher","full_teacher")}
        scores = {}
        for arm in doc["arms"]:
            tokens = paired(run,i,arm)
            if len(tokens)!=63 or [(r["j"],r["label"]) for r in tokens]!=[(r["j"],r["label"]) for r in ref]:
                raise ValueError("missing targets")
            saved = next(r for r in run if r["kind"]=="arm_complete" and (r["i"],r["arm"])==(i,arm))
            visits = sorted({s//24 for s in saved["slots"]})
            if len(saved["slots"])!=24*len(visits):
                raise ValueError("partial physical sweep")
            retained = {}
            for col,what in enumerate(("optimal_block","optimal_word") if arm.startswith("each_") else ("optimal_block",)):
                values=[]
                for n in range(len(visits)):
                    from_tokens=mean(r["mean_retained_by_visit"][n][col] for r in tokens)
                    from_heads=mean(head[col] for layer in saved["head_retained"][24*n:24*(n+1)] for head in layer)
                    if abs(from_tokens-from_heads)>1e-6:
                        raise ValueError("inconsistent retained attention mass")
                    values.append(from_tokens)
                retained[what]=values
            if "optimal_word" in retained and any(w<b-1e-6 for b,w in zip(retained["optimal_block"],retained["optimal_word"],strict=True)):
                raise ValueError("invalid maximum token mass")
            kl=mean(r["kl"] for r in tokens)
            if kl!=saved["kl"]:
                raise ValueError("wrong online KL")
            scores[arm]=dict(kl=kl,nll_excess=mean(r["nll"]-t["nll"] for r,t in zip(tokens,ref,strict=True)),
                             top_matches=sum(r["top"]==t["top"] for r,t in zip(tokens,ref,strict=True)),
                             recovered_fraction=(refs["wide_teacher"]-kl)/(refs["wide_teacher"]-refs["full_teacher"]),
                             visits=[[1,3,4][j] for j in visits],retained=retained)
        if i==0:
            go=any(s["kl"]<=.02 or s["recovered_fraction"]>=.4 for s in scores.values())
            better=min(("middle_only","final_only"),key=lambda a:scores[a]["kl"])
            arms=["early_exact",better,"each_block","each_token"] if go else ["each_block","each_token"]
            if go!=decision["first_qualified"] or arms!=decision["second_arms"]:
                raise ValueError("replication decision mismatch")
        elif doc["arms"]!=decision["second_arms"]:
            raise ValueError("missing replication arms")
        books[doc["name"]]=dict(references=refs,arms=scores)
    times=[r["seconds"] for r in run if r["kind"]=="document_complete"]
    if (len(books)==1 and times[0]<=95) or run[-1]["seconds"]>190:
        raise ValueError("unexpected resource result")
    feasible=[]
    if len(books)==2:
        common=set.intersection(*(set(b["arms"]) for b in books.values()))
        feasible=sorted(a for a in common if all(b["arms"][a]["kl"]<=.02 and b["arms"][a]["nll_excess"]<=.05 for b in books.values()))
    return dict(revision=run[0]["revision"],books=books,decision=decision,quality_eligible=feasible,
                book_seconds=times,total_seconds=run[-1]["seconds"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","source","core"):
        parser.add_argument(name,type=Path)
    print(json.dumps(report(**vars(parser.parse_args())),indent=2))
