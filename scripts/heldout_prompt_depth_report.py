"""Verify blind-book membership, measured latency, and paired quality for each prompt depth."""

import argparse
import json
from pathlib import Path

from core_depth_report import read
from recurrent_prefill_report import arm_summary


def report(raw,panel,previous,exclusions,development):
    rows,old,dev=read(raw),read(previous),read(development)
    m=json.loads(panel.read_text())
    docs=sorted(m["books"],key=lambda d:int(d["size"]),reverse=True)
    used={int(r["metadata"]["id"]) for r in old if r["kind"]=="document" and r["corpus"]=="pg19"}
    for p in exclusions:
        used.update(int(Path(r["name"]).stem) for r in json.loads(p.read_text())["books"])
    if (len(docs)!=3 or len(used)!=20 or m["seed"]!=76001 or rows[0]["revision"]!=dev[0]["revision"]
        or rows[0]["prefix"]!=dev[0]["prefix"] or not rows[0]["address_check"]
        or any(int(Path(d["name"]).stem) in used or int(d["size"])<500000 for d in docs)):
        raise ValueError("different source population, shape, or run")
    check=next(r for r in rows if r["kind"]=="check")
    if not check["top_match"] or check["kl"]>.005:
        raise ValueError("unmatched ordinary prefill")
    books={}
    elapsed=0.
    stopped=False
    for doc in (r for r in rows if r["kind"]=="document"):
        i=doc["i"]
        if i!=len(books) or stopped or doc["name"]!=docs[i]["name"] or len(doc["labels"])!=64:
            raise ValueError("unexpected or partial book")
        paths={r["arm"]:r for r in rows if r.get("i")==i and r["kind"]=="arm"}
        order=["native","three","two"]
        order=order[i:]+order[:i]
        if doc["arms"]!=order or list(paths)!=order or paths["native"]["first_replay_kl"]>.005:
            raise ValueError("different arm order or failed dense validation")
        results={a:arm_summary(a,r,paths["native"],rows[0]["prefix"],63) for a,r in paths.items()}
        for a,v in results.items():
            v["quality_pass"]=v["kl"]<=.02 and v["nll_excess"]<=.05
            v["speed_vs_four"]=results["native"]["total_s"]/v["total_s"]
            v["steady_speed_vs_four"]=results["native"]["steady_total_s"]/v["steady_total_s"]
        fastest=min((a for a in results if results[a]["quality_pass"]),key=lambda a:results[a]["total_s"])
        end=next(r for r in rows if r.get("i")==i and r["kind"]=="document_complete")
        elapsed+=end["seconds"]
        stopped=(i==0 and end["seconds"]>82) or (i==1 and elapsed>155)
        if stopped!=end["stop"]:
            raise ValueError("resource decision differs")
        full,three,two=(results[a] for a in ("native","three","two"))
        deadline=min(full["total_s"]/1.3,three["total_s"]/1.1)
        books[doc["name"]]=dict(arms=results,fastest_passing=fastest,seconds=end["seconds"],
                                joint_deadline_s=deadline,extra_s_after_two=deadline-two["total_s"],
                                zero_extra_vs_three=three["total_s"]/two["total_s"],
                                kl_reduction_needed_after_two=max(0.,1-.02/two["kl"]) if two["kl"]>0 else 0.)
    if (not stopped and len(books)!=3) or rows[-1]["seconds"]>235:
        raise ValueError("partial request or resource budget exceeded")
    all_three=len(books)==3 and all(b["arms"]["three"]["quality_pass"] and
                                    b["arms"]["three"]["speed_vs_four"]>=1.1 for b in books.values())
    return dict(revision=rows[0]["revision"],books=books,three_matches_all=all_three,seconds=rows[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","panel","previous","development"):
        p.add_argument(name,type=Path)
    p.add_argument("--exclusions",nargs="+",type=Path,required=True)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
