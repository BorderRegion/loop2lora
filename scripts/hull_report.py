"""Aggregate certified distance brackets into explained projected attention change."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def report(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("incomplete distance measurement")
    sums = defaultdict(lambda:defaultdict(float))
    counts = defaultdict(int)
    for r in rows:
        if r["kind"] != "hull":
            continue
        key = (r["corpus"],r["future"],r["bank"])
        counts[key] += len(r["baseline"])
        for name in ("baseline","teacher_routing","distance_upper","distance_lower"):
            sums[key][name] += sum(r[name])
    if set(counts.values()) != {8*16*4,4*16*4} or len(sums)!=8:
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
