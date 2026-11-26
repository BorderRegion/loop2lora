"""Normalize every value bank against the same native projected attention change."""

import argparse
import json
from itertools import product
from pathlib import Path


def explain(groups):
    denominator = groups["own"]["baseline"]
    return {arm:dict(feasible=1-g["distance_upper"]/denominator,
                     maximum=1-g["distance_lower"]/denominator,
                     teacher_routing=1-g["teacher_routing"]/denominator)
            for arm,g in groups.items()}


def report(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("unfinished experiment")
    setup = rows[0]
    docs = {(r["corpus"],r["i"]):r for r in rows if r["kind"]=="document"}
    cells = {(r["corpus"],r["i"],r["layer"],r["arm"]):r for r in rows if r["kind"]=="hull"}
    if len(cells) != sum(r["kind"]=="hull" for r in rows):
        raise ValueError("duplicate hull measurement")
    output = {}
    for corpus,ids in (("wiki",range(32,40)),("pg19",range(4))):
        panel = list(product(ids,setup["layers"]))
        groups = {}
        by_layer = {l:{} for l in setup["layers"]}
        for arm in setup["arms"]:
            totals = dict.fromkeys(("baseline","teacher_routing","distance_upper","distance_lower"),0.)
            for l in by_layer:
                by_layer[l][arm] = totals.copy()
            for i,l in panel:
                row = cells.pop((corpus,i,l,arm))
                expected_donor = i
                if arm.endswith("next") or arm.endswith("half"):
                    shift = 1 if arm.endswith("next") else len(ids)//2
                    expected_donor = ids[(ids.index(i)+shift)%len(ids)]
                if row["donor"]!=expected_donor:
                    raise ValueError("donor mismatch")
                for name in totals:
                    if len(row[name]) != len(docs[corpus,i]["queries"]):
                        raise ValueError("query panel mismatch")
                    value = sum(row[name])
                    totals[name] += value
                    by_layer[l][arm][name] += value
            groups[arm] = totals
        limits = explain(groups)
        own = limits["own"]
        diffs = {arm:[own["feasible"]-v["maximum"],own["maximum"]-v["feasible"]]
                 for arm,v in limits.items() if arm!="own"}
        if any(lower>upper for lower,upper in diffs.values()):
            raise ValueError("invalid difference interval")
        output[corpus] = dict(layer_queries=sum(len(docs[corpus,i]["queries"]) for i,l in panel),
                              native_squared_change=groups["own"]["baseline"],explained=limits,
                              own_minus_control=diffs,per_layer={l:explain(g) for l,g in by_layer.items()})
    if cells:
        raise ValueError("unexpected hull measurement")
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2,allow_nan=False))
