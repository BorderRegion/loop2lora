"""Amortize the measured cost of creating a 32K prompt over a shared decoder."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from core_depth_report import read


def costs(row, outputs):
    prep = row["build_s"]+row["first_s"]-row["validation_only_s"]
    return prep+(row["directory_s"] if outputs>1 else 0.)


def measured(row, outputs):
    if outputs<1 or outputs>1+len(row["ms"]):
        raise ValueError("no corresponding measured decoder steps")
    return costs(row, outputs)+sum(row["ms"][:outputs-1])/1000


def speed(prep_a, prep_b, token_cost, outputs):
    tail = (outputs-1)*token_cost
    return (prep_a+tail)/(prep_b+tail)


def maximum_outputs(a, b, token_cost, goal):
    # Creation of the sparse key directory is needed starting with the second output.
    before_decode = costs(a, 2)-goal*costs(b, 2)
    upper = 1+math.floor(before_decode/((goal-1)*token_cost))
    if upper<2:
        return int(costs(a, 1)>=goal*costs(b, 1))
    if speed(costs(a, 2),costs(b, 2),token_cost,upper)<goal or speed(
            costs(a, 2),costs(b, 2),token_cost,upper+1)>=goal:
        raise ValueError("wrong integer break-even")
    return upper


def report(depth, sparse):
    depth, sparse = read(depth), read(sparse)
    if depth[0]["revision"]!=sparse[0]["revision"] or depth[0]["prefix"]!=sparse[0]["prefix"]:
        raise ValueError("incompatible traces")
    doc = {r["i"]:r for r in depth if r["kind"]=="document"}
    other = {r["i"]:r for r in sparse if r["kind"]=="document"}
    a = {(r["i"],r["arm"]):r for r in depth if r["kind"]=="arm"}
    b = {(r["i"],r["arm"]):r for r in sparse if r["kind"]=="arm"}
    result = dict(revision=depth[0]["revision"], prefix=depth[0]["prefix"], measured_output_limit=64, books={})
    for i, record in doc.items():
        if any(record[k]!=other[i][k] for k in ("name","token_sha256","labels","char_offset")):
            raise ValueError("different natural continuation")
        three, two = a[i,"three"], a[i,"two"]
        fixed, same_run = b[i,"fixed"], b[i,"three"]
        d = median(three["ms"][-56:])/1000
        for row in (two, three, fixed, same_run):
            if len(row["ms"])!=63 or abs(measured(row,64)-row["total_s"])>.025:
                raise ValueError("recorded schedule does not add up")
        book = dict(decoder_ms=1000*d, fixed_passes=fixed["kl"]<=.02 and fixed["nll_excess"]<=.05, comparisons={})
        for name, ref, candidate in (("free_repair",three,two), ("fixed",same_run,fixed)):
            at = {}
            for outputs in (1,16,32,64,128,256,512):
                projected = speed(costs(ref,outputs),costs(candidate,outputs),d,outputs)
                at[outputs] = dict(common_decoder_ratio=projected)
                if outputs<=64:
                    at[outputs]["recorded_path_ratio"] = measured(ref,outputs)/measured(candidate,outputs)
            book["comparisons"][name] = dict(at=at, prepared_reference_s=costs(ref,2),
                                             prepared_candidate_s=costs(candidate,2),
                                             max_outputs={str(goal):maximum_outputs(ref,candidate,d,goal)
                                                          for goal in (1.1,1.2)})
        result["books"][record["name"]] = book
    if len(result["books"])!=3:
        raise ValueError("missing an independent book")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("depth", type=Path)
    p.add_argument("sparse", type=Path)
    print(json.dumps(report(**vars(p.parse_args())), indent=2))
