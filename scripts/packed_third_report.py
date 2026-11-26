"""Verify measured four-bit storage and contrast the same prompt history budget."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read


def report(raw, sparse, ordinary, serving):
    data, old, three = read(raw),read(sparse),read(ordinary)
    batches=json.loads(serving.read_text())
    s=data[0]
    if (s["revision"]!=old[0]["revision"] or s["revision"]!=three[0]["revision"] or
            not any(r["kind"]=="device_check" and r["passed"] for r in data)):
        raise ValueError("different checkpoint or missing on-device checks")
    prior={(r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    original={r["i"]:r for r in three if r["kind"]=="arm" and r["arm"]=="three"}
    books={}
    for doc in (r for r in data if r["kind"]=="document"):
        idx=doc["i"]
        a={r["arm"]:r for r in data if r["kind"]=="arm" and r["i"]==idx}
        k,teacher=a["packed"],a["native"]
        n=s["prefix"]
        tail=1+len(doc["labels"])
        base=(2*(n-1)+4*tail)*24*2*16*128*2
        codes=n*24*2*16*128//2
        scales=n*24*2*16*(128//s["group"])*2
        m=prior[idx,"mass"]
        if k["cache_bytes"]!=base+codes+scales or teacher["top"]!=prior[idx,"native"]["top"]:
            raise ValueError("storage ledger or native teacher differs")
        if (abs(mean(k["token_kl"][1:])-k["kl"])>1e-7 or
                abs(mean(a-b for a,b in zip(k["nll"][1:],teacher["nll"][1:],strict=True))-k["nll_excess"])>1e-6):
            raise ValueError("invalid aligned quality metrics")
        summary={key:k[key] for key in ("kl","nll_excess","cache_bytes","peak_bytes","total_s","build_s",
                                         "first_s","directory_s","decode_s")}
        summary.update(median_decode_ms=median(k["ms"]),top_matches=sum(a==b for a,b in
                       zip(k["top"][1:],teacher["top"][1:],strict=True)))
        original_three=original[idx]
        books[doc["name"]]=dict(packed=summary,physical_base_bytes=base,code_bytes=codes,scale_bytes=scales,
                                 sparse_cache_bytes=m["cache_bytes"],sparse_total_s=m["total_s"],sparse_kl=m["kl"],
                                 native_three_kl=original_three["kl"],native_three_total_s=original_three["total_s"],
                                 native_three_build_s=original_three["build_s"],
                                 relative_bytes=k["cache_bytes"]/m["cache_bytes"],
                                 gate=k["cache_bytes"]<=1.02*m["cache_bytes"] and k["kl"]<=.02 and k["nll_excess"]<=.05)
    ready=next(r["allocated"] for r in batches["directories"] if r["layout"]=="compact" and r["ready"]==3)
    first=next(iter(books.values()))
    difference=first["packed"]["cache_bytes"]-first["sparse_cache_bytes"]
    return dict(revision=s["revision"],books=books,all_gate=len(books)==3 and all(b["gate"] for b in books.values()),
                serving_geometry=dict(prior_ready_bytes=ready,delta_payload_three=3*difference,
                    ready_if_only_payload_changes=ready+3*difference,device_bytes=batches["device_bytes"],
                    measured_packed_concurrency=False),complete=data[-1])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","sparse","ordinary","serving"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.raw,a.sparse,a.ordinary,a.serving),indent=2,allow_nan=False))
