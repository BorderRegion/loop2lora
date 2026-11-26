"""Aggregate certified distance brackets into explained projected attention change."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path


def report(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("incomplete distance measurement")
    setup = rows[0]
    layers = setup.get("layers",range(4))
    futures = setup.get("target_loops",(6,8))
    banks = setup.get("banks",("four","three_and_four"))
    documents = [(r["corpus"],r["i"]) for r in rows if r["kind"] == "document"]
    panel = [("wiki",i) for i in range(32,40)] + [("pg19",i) for i in range(4)]
    if sorted(documents) != sorted(panel):
        raise ValueError("unexpected document panel")
    queries = {(r["corpus"],r["i"]):len(set(r["queries"])) for r in rows if r["kind"] == "document"}
    if set(queries.values()) != {16}:
        raise ValueError("unexpected query panel")
    expected = set(product(documents,layers,futures,banks))
    sums = defaultdict(lambda:defaultdict(float))
    counts = defaultdict(int)
    for r in rows:
        if r["kind"] != "hull":
            continue
        doc = (r["corpus"],r["i"])
        cell = (doc,r["layer"],r["future"],r["bank"])
        if cell not in expected:
            raise ValueError("duplicate or unexpected hull measurement")
        expected.remove(cell)
        key = (r["corpus"],r["future"],r["bank"])
        counts[key] += len(r["baseline"])
        for name in ("baseline","teacher_routing","distance_upper","distance_lower"):
            if len(r[name]) != queries[doc]:
                raise ValueError("partial query measurement")
            sums[key][name] += sum(r[name])
    if expected:
        raise ValueError("incomplete corpus, layer, or visit coverage")
    out = {}
    for (corpus,future,bank),s in sums.items():
        out.setdefault(corpus,{}).setdefault(future,{})[bank] = dict(
            layer_queries=counts[corpus,future,bank],
            teacher_routing_explained=1-s["teacher_routing"]/s["baseline"],
            feasible_explained=1-s["distance_upper"]/s["baseline"],
            max_explained=1-s["distance_lower"]/s["baseline"])
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2))
