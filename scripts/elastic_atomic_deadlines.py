"""Certify the two-client ceiling for indivisible full-depth actions under a measured price menu."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement
import json
from pathlib import Path

from elastic_block_report import audit_run, read_log, sha


def blackouts(path, manifest_hash):
    records = read_log(path)
    if records[-1]["kind"] != "complete" or records[0]["manifest_sha256"] != manifest_hash:
        raise ValueError("incomplete timing source or wrong manifest")
    result = []
    for record in (r for r in records if r["kind"]=="arm" and r["order"]==1):
        if record["failures"]:
            raise ValueError("failed native validation")
        slots = sorted({cell["slot"] for tick in record["blocks"] for cell in tick["lanes"]})
        times = {s: lane["delivery_ns"] for s, lane in zip(slots, record["lanes"], strict=True)}
        cursor = dict.fromkeys(slots, 0)
        previous = 0
        for index, tick in enumerate(record["blocks"]):
            first, last, widths = [], [], []
            for cell in tick["lanes"]:
                s = cell["slot"]
                first.append(times[s][cursor[s]+1])
                cursor[s] += cell["commits"]
                last.append(times[s][cursor[s]])
                widths.append(len(cell["proposed"])+1)
            gap = min(first)-previous
            if gap <= 0 or sum(widths)!=tick["positions"]:
                raise ValueError("invalid cross-tick no-delivery interval")
            result.append((tuple(sorted(widths)), gap, dict(file=path.name, arm=record["arm"],
                          panel=record["panel"], first_row=record["lanes"][0]["row"], block=index)))
            previous = max(last)
        if any(cursor[s] != len(t)-1 for s,t in times.items()):
            raise ValueError("unaccounted delivered token")
    return result


def certificate(single, joint, tighter, peer, n, percent):
    # From the last receipt of the tight client to its next receipt, a full
    # peer-only dispatch and a later dispatch contain two disjoint blackouts.
    minimum_blocks_to_finish = (n+3)//4
    conditions = dict(joint_too_late=percent*joint > 100*tighter,
                      peer_then_tight_too_late=percent*2*single > 100*tighter,
                      tight_done_then_peer_too_late=percent*(1+minimum_blocks_to_finish)*single > 100*peer)
    return dict(price_percent=percent, conditions=conditions, upper_clients=1 if all(conditions.values()) else 2)


def main(args):
    meta = json.loads(args.manifest.read_bytes())
    rows = {r["row"]:r for r in meta["requests"]}
    digest = sha(args.manifest)
    table = json.loads(args.deadlines.read_bytes())
    if table["manifest_sha256"] != digest:
        raise ValueError("wrong SLO table")
    deadlines = next(x["deadline_table"] for x in table["panels"] if x["model"]=="ouro")
    prices = defaultdict(list)
    for path in [*args.earlier, args.trial]:
        for layout, gap, witness in blackouts(path,digest):
            prices[layout].append((gap,witness))
    expected = {(w,) for w in range(1,5)} | set(combinations_with_replacement(range(1,5),2))
    if set(prices) != expected:
        raise ValueError(f"full shape menu incomplete: {sorted(expected-set(prices))}")
    cost = {key:min(x[0] for x in v) for key,v in prices.items()}
    single = min(cost[k] for k in cost if len(k)==1)
    joint = min(cost[k] for k in cost if len(k)==2)
    trial = audit_run(args.trial,rows,deadlines,digest)
    bounds = []
    for name in sorted({r["panel"] for r in trial["rows"]}):
        panel = [r for r in trial["rows"] if r["panel"] == name]
        clients = sorted(panel[0]["clients"],key=lambda c:(c["itl_limit_ns"],c["row"]))
        tight, peer = clients
        d,e = tight["itl_limit_ns"],peer["itl_limit_ns"]
        n = tight["gaps"]
        actions = (n+3)//4+1
        escape = max(Fraction(d,joint),Fraction(d,2*single),Fraction(e,actions*single))
        bounds.append(dict(panel=name, tighter_row=tight["row"], tight_remaining=n, tight_limit_ns=d,
                           peer_limit_ns=e, first_possible_uniform_scale=str(escape),
                           required_uniform_price_cut_fraction=1-float(escape),
                           scenarios=[certificate(single,joint,d,e,n,p) for p in (100,95,80,70)],
                           service=[dict(arm=r["arm"],order=r["order"], elapsed_ns=r["elapsed_ns"],
                                         clients_passing=r["clients_with_all_gaps_on_time"],clients=r["clients"])
                                    for r in panel]))
    compact = []
    for shape, obs in sorted(prices.items()):
        best = min(obs,key=lambda z:z[0])
        compact.append(dict(widths=shape,samples=len(obs),minimum_blackout_ns=best[0],
                            maximum_blackout_ns=max(p[0] for p in obs),minimum_witness=best[1]))
    result=dict(scope="Both native first tokens delivered at a common epoch. Each full-depth action immediately "
                      "delivers, with the minimum measured or discounted no-delivery gap for its shape. "
                      "Sorted shape is free to use either slot order. Per-request maximum gap is the objective.",
                sources={p.name:sha(p) for p in [*args.earlier,args.trial]},manifest_sha256=digest,
                deadlines_sha256=sha(args.deadlines),prices=compact,minimum_single_ns=single,
                minimum_joint_ns=joint,bounds=bounds)
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","deadlines","trial","output"):
        p.add_argument(key,type=Path)
    p.add_argument("earlier",type=Path,nargs="+")
    main(p.parse_args())
