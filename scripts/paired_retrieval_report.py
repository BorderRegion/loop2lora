"""Verify swapped labels, replay consistency and the prospective retrieval stop."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def summarize(records, questions):
    if set(records)!={0,1}:
        raise ValueError("missing material variant")
    result = {}
    for q in questions:
        a,b = (records[s]["responses"][q["id"]] for s in (0,1))
        if (a["gold"],a["foil"])!=(b["foil"],b["gold"]) or any(
                abs(x["margin"]-x["gold_logp"]+x["foil_logp"])>1e-5 for x in (a,b)):
            raise ValueError("labels or log odds did not match")
        result[q["id"]] = dict(reverses=a["margin"]>0 and b["margin"]>0,
                               mean_margin=mean((a["margin"],b["margin"])),
                               free_correct=int(a["top"]==a["gold"])+int(b["top"]==b["gold"]))
    return result


def report(raw, questions):
    rows = read(raw)
    spec = json.loads(questions.read_text())
    if (rows[0]["revision"]!=spec["revision"] or rows[0]["questions_sha256"]!=hashlib.sha256(questions.read_bytes()).hexdigest()
            or rows[-1]["seconds"]>340 or spec["seed"]!=85001):
        raise ValueError("different task or exceeded budget")
    result = dict(revision=spec["revision"], seconds=rows[-1]["seconds"], books={})
    ended = False
    for doc in (r for r in rows if r["kind"]=="document"):
        i = doc["i"]
        book = spec["books"][i]
        if ended or doc["name"]!=book["name"] or doc["variants"]!=book["variants"] or len(book["changed_positions"])!=2:
            raise ValueError("changed material or ran beyond the stopping rule")
        local = [r for r in rows if r.get("i")==i]
        gate = next(r for r in local if r["kind"]=="gate")
        end = next(r for r in local if r["kind"]=="document_complete")
        results = {}
        for pair in (r for r in local if r["kind"]=="paired"):
            arm = pair["arm"]
            records = {r["swap"]:r for r in local if r["kind"]=="answer" and r["arm"]==arm}
            fields = summarize(records,book["questions"])
            if fields!=pair["queries"] or i==0 and arm in ("dense","native") and not (0<=records[0]["replay_error"]<=1e-4):
                raise ValueError("inconsistent recorded pairs or question replay")
            direct = [v for k,v in fields.items() if k.startswith("direct")]
            results[arm] = dict(queries=fields, direct_pairs=sum(v["reverses"] for v in direct),
                                direct_mean_margin=mean(v["mean_margin"] for v in direct))
        gates = [results[a]["direct_pairs"]==2 and results[a]["direct_mean_margin"]>=1 for a in ("dense","native")]
        reason = ("dense reference cannot recover both direct swaps" if not gates[0] else
                  "wide reader cannot recover both direct swaps" if not gates[1] else
                  "reference time" if gate["seconds"]>90 else None)
        if gate["reason"]!=reason or reason and (set(results)!={"dense","native"} or end["reason"]!=reason):
            raise ValueError("incorrect decision after the references")
        ended = end["reason"] is not None
        result["books"][doc["name"]] = dict(arms=results, end_reason=end["reason"], seconds=end["seconds"])
    if len(result["books"])<len(spec["books"]) and not ended:
        raise ValueError("incomplete retrieval task")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("questions", type=Path)
    print(json.dumps(report(**vars(p.parse_args())), indent=2))
