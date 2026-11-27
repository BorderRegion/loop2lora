"""Solve the best zero-disagreement accept/deepen policy measurable from one observed gap."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def solve(records, shallow, full):
    groups = defaultdict(list)
    for gap, agrees in records:
        if not isfinite(gap) or gap < 0:
            raise ValueError("invalid shallow margin")
        groups[gap].append(agrees)
    n = len(records)
    changed = [g for g,a in records if not a]
    last_change = max(changed, default=-1)
    counts = {
        "any_gap_function": sum(len(a) for a in groups.values() if all(a)),
        "monotone": sum(g > last_change for g,a in records),
        "high_gap_with_oracle": sum(g > 2 and a for g,a in records),
        "oracle_unchanged": sum(a for g,a in records),
    }
    need = ceil((n*full*(1-1/1.15))/(full-shallow))
    curves = {}
    for name,k in counts.items():
        cost = (k*shallow+(n-k)*full)/n
        curves[name] = dict(accepted=k, fraction=k/n, ideal_read_ratio=full/cost,
                            extra_budget_for_15pct=full/1.15-cost)
    return dict(positions=n, required_accepts_for_15pct=need, unique_gaps=len(groups), max_changed_gap=last_change,
                with_high_gap=sum(g>2 for g,a in records), changed_with_high_gap=sum(g>2 and not a for g,a in records),
                mixed_gap_examples=sorted([dict(gap=g,correct=sum(a),changed=len(a)-sum(a)) for g,a in groups.items()
                                                if 0<sum(a)<len(a)],key=lambda a:-(a["correct"]+a["changed"]))[:3],
                policies=curves)


def main(args):
    observations=[json.loads(s) for s in args.panel.read_text().splitlines()]
    costs=json.loads(args.prices.read_text())
    if observations[-1]["kind"]!="complete" or observations[0]["revision"]!=costs["revision"]:
        raise ValueError("mismatched model or incomplete evidence")
    labels={(r["corpus"],r["i"],r["arm"]):r["chosen"] for r in observations if r["kind"]=="arm"}
    cases=defaultdict(list)
    for r in observations:
        if r["kind"]!="geometry":
            continue
        corpus, doc, mode=r["corpus"],r["i"],r["source"]
        a,b=labels[corpus,doc,mode],labels[corpus,doc,{"bf4":"bf8","q4":"q8"}[mode]]
        cases[corpus,mode].extend((float(g),x==y) for g,x,y in zip(r["margin"],a,b,strict=True))
    out={}
    for mode,prefix in (("bf4","bf16"),("q4","q4")):
        c4,c8=(costs["prices"][f"{prefix}_{depth}"] for depth in (4,8))
        domains={d:cases[d,mode] for d in ("wiki_test","pg19")}
        if sum(map(len,domains.values()))!=3584:
            raise ValueError("position manifest changed")
        domains["pooled"]=domains["wiki_test"]+domains["pg19"]
        out[mode]={d:solve(records,c4,c8) for d,records in domains.items()}
    print(json.dumps(dict(revision=costs["revision"],wiki_revision=costs["wiki_revision"],
                          panel_sha256=digest(args.panel),prices_sha256=digest(args.prices),protocol_sha256=digest(args.protocol),
                          script_sha256=digest(Path(__file__)),results=out),indent=2,allow_nan=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("panel","prices","protocol"):
        p.add_argument(arg,type=Path)
    main(p.parse_args())
