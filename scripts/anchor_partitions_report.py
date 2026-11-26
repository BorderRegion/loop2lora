"""Compare one-time ranking and correction to two matched residual-sharing controls."""

import argparse
import json
from pathlib import Path

from attention_partitions_report import aggregate
from core_depth_report import read


def index_sizes(n,layers=24,heads=16):
    starts=range(0,n,256)
    blocks=[sum(b%16==8 for b in range(2,start//8)) for start in starts]
    per_tile=sum(blocks)*heads*layers
    per_query=sum(m*min(256,n-start) for m,start in zip(blocks,starts,strict=True))*heads*layers
    return dict(tile_u16_bytes=2*per_tile,query_u16_bytes=2*per_query,
                one_bf16_vector_and_fp32_log_per_query_bytes=n*heads*layers*(128*2+4))


def report(raw,prior_raw,prior_summary):
    trace,prior=read(raw),read(prior_raw)
    ref=json.loads(prior_summary.read_text())
    if trace[0]!=prior[0] or trace[0]["revision"]!=ref["revision"]:
        raise ValueError("inconsistent model, input length or matched read count")
    book_ids=[r for r in trace if r["kind"]=="document"]
    if book_ids!=[r for r in prior if r["kind"]=="document"][:len(book_ids)]:
        raise ValueError("inconsistent books")
    passed={"tile":True,"query":True}
    books={}
    for doc in book_ids:
        name=doc["name"]
        summary={}
        for depth in (2,3):
            rows=[r for r in trace if r["kind"]=="layer" and r["i"]==doc["i"] and r["depth"]==depth]
            errors=aggregate(rows,trace[0]["positions"])
            earlier=ref["books"][name]["depths"][str(depth)]["relative_sse"]
            if depth==2:
                for k,old in (("sparse","sparse"),("moments","value_delta")):
                    if abs(errors["query_"+k]/earlier["previous_top_"+old]-1)>.005:
                        raise ValueError("failed to reproduce fresh prior query baseline or equivalent estimator")
            gains={}
            for support in passed:
                controls={k:errors[support+"_"+k] for k in ("sparse","ditfast","rettention")}
                best=min(controls,key=controls.get)
                err=errors[support+"_moments"]
                gain=1-err/controls[best]
                passed[support]&=gain>=.15 and (depth==3 or err<=2*earlier["previous_top_sparse"])
                gains[support]=dict(best_control=best,gain=gain,vs_fresh_query_sparse=err/earlier["previous_top_sparse"])
            summary[depth]=dict(relative_sse=errors,comparisons=gains,
                                max_dense_relative=max(r["max_dense_relative"] for r in rows))
        elapsed=next(r["seconds"] for r in trace if r["kind"]=="document_complete" and r["i"]==doc["i"])
        books[name]=dict(seconds=elapsed,depths=summary)
    seconds=trace[-1]["seconds"]
    if trace[-1]["kind"]!="complete" or seconds>100 or len(books)!=(1 if next(iter(books.values()))["seconds"]>50 else 2):
        raise ValueError("resource protocol mismatch")
    return dict(revision=ref["revision"],books=books,passes=passed,seconds=seconds,
                storage=index_sizes(trace[0]["prefix"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","prior_raw","prior_summary"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
