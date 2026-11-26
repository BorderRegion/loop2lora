"""Verify contiguous query measurements and compare first-loop policies across both books."""

import argparse
import base64
import json
import math
import struct
import zlib
from pathlib import Path

from core_depth_report import read
from query_budget import grouped, measure


def unpack(value, n):
    values = struct.unpack(f"<{n}f", zlib.decompress(base64.b64decode(value, validate=True)))
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid tile measurements")
    return values


def calibrate(values, old_other, target_other):
    before = grouped(old_other, lambda l,j:l)
    after = grouped(target_other, lambda l,j:l)
    return {cell:x*after[cell]/max(1e-12,before[cell]) for cell,x in values.items()}


def report(raw, reference, time_budget):
    trace, ref = read(raw), read(reference)
    timing = json.loads(time_budget.read_text())
    cfg = trace[0]
    n = cfg["prefix"]
    tiles = n//32
    if (cfg["revision"]!=ref[0]["revision"] or cfg["revision"]!=timing["revision"] or n!=ref[0]["prefix"]
        or (cfg["query_tile"],cfg["local_block"],cfg["sink"])!=(32,256,16)):
        raise ValueError("changed experiment layout")
    far = [32*max(0,32*j//256*256-16) for j in range(tiles)]
    cost = {(l,j):f for l in range(24) for j,f in enumerate(far) if f}
    all_pairs = n*(n+1)//2
    dense_fraction = 1-.6*sum(far)/all_pairs
    energy, measured, documents = {},{},{}
    old = {(r["i"],r["depth"],r["layer"]):r for r in ref if r["kind"]=="layer"}
    ground = {r["i"]:r for r in ref if r["kind"]=="document"}
    for doc in (r for r in trace if r["kind"]=="document"):
        i = doc["i"]
        local = [r for r in trace if r.get("i")==i]
        if any(doc[k]!=ground[i][k] for k in ("name","char_offset","token_sha256")):
            raise ValueError("different source text")
        kernel = next(r["error"] for r in local if r["kind"]=="kernel_check")
        elapsed = next(r["seconds"] for r in local if r["kind"]=="document_complete")
        documents[i] = dict(name=doc["name"], kernel_error=kernel, seconds=elapsed, controls={})
        if kernel>.001:
            raise ValueError("incorrect local attention")
        for d in (1,2,3):
            rows = [r for r in local if r["kind"]=="layer" and r["depth"]==d]
            if [r["layer"] for r in rows]!=list(range(24)):
                raise ValueError("lost layer")
            energy[i,d] = sum(sum(unpack(r["energy"],tiles)) for r in rows)
            for k in ("local","two_post","two_pre"):
                measured[i,d,k] = {(r["layer"],j):v for r in rows
                                   for j,v in enumerate(unpack(r[k],tiles)) if far[j]}
            if d>1:
                expected = sum(sum(old[i,d,l]["sse"]["local"]) for l in range(24))
                obs = sum(sum(r["old_positions"]) for r in rows)
                rel = abs(obs/expected-1)
                check = next(r["error"] for r in local if r["kind"]=="control" and r["depth"]==d)
                if rel>.04 or abs(rel-check)>1e-7:
                    raise ValueError("explicit reference differs")
                documents[i]["controls"][d] = rel
    if len(documents)!=(1 if documents[0]["seconds"]>60 else 2) or trace[-1]["seconds"]>145:
        raise ValueError("resource agreement violated")
    books = {}
    eligible = {"first_all","first_two_post","first_two_pre"}
    if len(documents)<2:
        return dict(revision=cfg["revision"], documents=documents, advance=[], seconds=trace[-1]["seconds"])
    for i, doc in documents.items():
        name = doc["name"]
        by_depth = {}
        for d in (2,3):
            err,other = measured[i,d,"local"], measured[1-i,d,"local"]
            static = dict(other_layer=grouped(other,lambda l,j:l),other_position=grouped(other,lambda l,j:j),
                          other_layer_quarter=grouped(other,lambda l,j:(l,j*4//tiles)),other_cell=other)
            guesses = dict(static)
            for arm,source in (("first_all","local"),("first_two_post","two_post"),("first_two_pre","two_pre")):
                guesses[arm] = calibrate(measured[i,1,source], measured[1-i,1,source], other)
            if d==3:
                guesses["second_all"] = calibrate(measured[i,2,"local"],measured[1-i,2,"local"],other)
            paths = measure(cost,err,guesses,energy[i,d])
            best = min(("uniform_expected",*static),key=lambda a:paths[a]["error"])
            lower = paths["fractional_oracle"]["error"]
            for a in ("first_all","first_two_post","first_two_pre"):
                value = paths[a]["error"]
                paths[a]["gain_vs_best_ordinary"] = 1-value/paths[best]["error"]
                paths[a]["ratio_to_lower_bound"] = value/lower
                if value>.8*paths[best]["error"] or value>2*lower:
                    eligible.discard(a)
            by_depth[d] = dict(all_local=sum(err.values())/energy[i,d],best_ordinary=best,arms=paths)
        b = timing["budgets"][name]
        books[name] = dict(loops=by_depth,modeled_aggregate_s=b["two_aggregates_s"]*dense_fraction,
                           extra_time_budget_s=b["all_replacement_budget_s"]-b["two_aggregates_s"]*dense_fraction)
    return dict(revision=cfg["revision"],tile_count=tiles,far_pair_budget=.4,pair_fraction=dense_fraction,
                documents=documents,books=books,advance=sorted(eligible),seconds=trace[-1]["seconds"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference","time_budget"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
