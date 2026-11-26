"""Compare inexpensive independent regional choices to matched and full-ranking controls."""

import argparse
import json
from pathlib import Path

from attention_partitions_report import aggregate
from core_depth_report import read


def report(raw,anchor_raw,anchor_summary,uniform_summary):
    trace,previous=read(raw),read(anchor_raw)
    anchor,uniform=(json.loads(p.read_text()) for p in (anchor_summary,uniform_summary))
    docs=[r for r in trace if r["kind"]=="document"]
    if trace[0]!=previous[0] or docs!=[r for r in previous if r["kind"]=="document"][:len(docs)]:
        raise ValueError("model, positions or input text changed")
    passed={"region":True,"centroid":True}
    vector_needed=passed.copy()
    books={}
    for doc in docs:
        name=doc["name"]
        depths={}
        for d in ("2","3"):
            rows=[r for r in trace if r["kind"]=="layer" and r["i"]==doc["i"] and r["depth"]==int(d)]
            error=aggregate(rows,trace[0]["positions"])
            global_sparse=anchor["books"][name]["depths"][d]["relative_sse"]["query_sparse"]
            uniform_error=uniform["books"][name]["depths"][d]["relative_sse"]
            comparison={}
            for arm in passed:
                controls={k:error[arm+"_"+k] for k in ("sparse","ditfast","rettention")}
                best=min(controls,key=controls.get)
                gain=1-error[arm+"_moments"]/controls[best]
                ratio=error[arm+"_moments"]/global_sparse
                passed[arm]&=gain>=.15 and ratio<=2
                comparison[arm]=dict(best_control=best,gain=gain,vs_global_sparse=ratio)
            depths[d]=dict(relative_sse=error,global_sparse=global_sparse,uniform_sparse=uniform_error["uniform_sparse"],
                           uniform_weighted=uniform_error["uniform_weighted"],comparisons=comparison,
                           max_dense_relative=max(r["max_dense_relative"] for r in rows))
        mean_effect={}
        for arm in passed:
            mass=sum(x["relative_sse"][arm+"_mass"] for x in depths.values())
            joint=sum(x["relative_sse"][arm+"_moments"] for x in depths.values())
            mean_effect[arm]=1-joint/mass
            vector_needed[arm]&=mean_effect[arm]>=.1
        elapsed=next(r["seconds"] for r in trace if r["kind"]=="document_complete" and r["i"]==doc["i"])
        books[name]=dict(seconds=elapsed,depths=depths,additional_value_gain=mean_effect)
    if trace[-1]["kind"]!="complete" or trace[-1]["seconds"]>100 or len(books)!=(1 if next(iter(books.values()))["seconds"]>50 else 2):
        raise ValueError("resource protocol mismatch")
    return dict(revision=trace[0]["revision"],books=books,passes=passed,vector_gain_on_both=vector_needed,
                packed_directory_bytes=anchor["storage"]["query_u16_bytes"]//4,seconds=trace[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","anchor_raw","anchor_summary","uniform_summary"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
