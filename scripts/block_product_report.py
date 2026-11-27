"""Price cached partial matrix products against executable low-bit/depth controls."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from coarse_step_report import legacy_controls, price_arm, price_at
from logit_direction import digest, read
from predictive_depth_budget import distinct_prices
from source_additivity import affordable_kl
from stable_depth_decisions import DOMAINS, align, keys, paired_net


def ledger(shapes, grouped, low, steps, setup, earlier):
    groups = [ceil(n/128) if grouped else 1 for m, n in shapes]
    partial_bytes = 4 * 2 * sum(m*g for (m, _), g in zip(shapes, groups))
    input_bytes = 4 * 2 * sum(128*g if grouped else n for (_, n), g in zip(shapes, groups))
    inverse_bytes = 4 * 16 * sum(groups)
    scans = earlier["layout"]["scans"]
    base = earlier["prices"]["q4_4"]
    anchor_write = partial_bytes + input_bytes
    prepare = input_bytes + inverse_bytes
    step = (scans["1"] if low else setup["adapter_bytes"]) + partial_bytes + 2*input_bytes + inverse_bytes
    total = base + anchor_write + prepare + steps*step
    repeat_scan = 4*(scans["4"]-setup["adapter_bytes"])
    return dict(partials=partial_bytes, inputs=input_bytes, gram_inverse=inverse_bytes, anchor_write=anchor_write,
                prepare=prepare, per_step=step, total=total, repeated_anchor_scan_total=total+repeat_scan)


def prior_controls(reports, d):
    controls = legacy_controls(reports, d)
    price = reports[183]["prices"]
    for a, v in reports[193]["domains"][d]["stats"].items():
        controls["193_"+a] = (price["q4_"+a.split("_")[-1]], v["kl"], v["nll"], v["matches"])
    for a in ("shallow", "deep", "old_own_coda"):
        v = reports[195]["domains"][d]["stats"][a]
        controls["195_"+a] = (price["q4_4" if a == "shallow" else "q4_6"], v["kl"], v["nll"], v["matches"])
    fitted = reports[196]["domains"][d]
    v = fitted["matched"]["ridge"]["0"]
    controls["196_ridge"] = (fitted["priced"]["ridge"]["bytes"], v["kl"], v["nll"], v["matches"])
    return controls


def main(args):
    log = read(args.capture)
    inputs = tuple(args.evidence/str(i)/"summary.json" for i in (183,185,186,188,189,190,191,193,195,196))
    reports = {int(p.parent.name):json.loads(p.read_text()) for p in inputs}
    previous = args.evidence/"183"/"capture.jsonl"
    setup = read(previous)[0]
    earlier = reports[183]
    ref = args.evidence/"183"/"metrics.npz"
    if (log[-1]["rows_sha"] != digest(args.rows) or log[0]["hashes"][str(args.protocol)] != digest(args.protocol)
            or log[0]["hashes"][str(previous)] != digest(previous) or log[0]["hashes"][str(ref)] != digest(ref)):
        raise ValueError("Inputs differ from capture")
    rows = np.load(args.rows, allow_pickle=False)
    old = np.load(ref, allow_pickle=False)
    order = align(old, keys(rows))
    for a in ("position", "target", "teacher_top"):
        np.testing.assert_array_equal(rows[a], old[a][order])
    shapes = [m["shape"] for m in setup["layers"]]
    charges = {}
    for depth in (6, 8):
        for arm in ("global","block_only","block"):
            charges[arm+str(depth)] = ledger(shapes, arm!="global", arm!="block_only", depth-4, setup, earlier)
    price = earlier["prices"]
    costs = {arm:v["total"] for arm,v in charges.items()}
    for depth in (4,6,8):
        costs["native"+str(depth)] = price["q4_"+str(depth)]
        if depth > 4:
            costs["last"+str(depth)] = price["anchor_"+str(depth)]
    domains = {}
    for d in DOMAINS:
        ix = rows["domain"] == d
        doc = rows["document"][ix]
        teacher = rows["teacher_top"][ix]
        n = len(teacher)
        stats = {}
        for arm in costs:
            top = rows[arm+"__top"][ix]
            stats[arm] = dict(kl=float(rows[arm+"__kl"][ix].mean(dtype=np.float64)),
                              nll=float(rows[arm+"__nll"][ix].mean(dtype=np.float64)), matches=int((top==teacher).sum()),
                              text=int((top==rows["target"][ix]).sum()))
        controls = prior_controls(reports, d)
        extra = [(v["price"], 1-v["actual_hits"]/n) for v in reports[191]["domains"][d]["sources"].values()]
        for arm, v in stats.items():
            if arm != "block8":
                controls["198_"+arm] = (costs[arm], v["kl"], v["nll"], v["matches"])
        kl_points = distinct_prices([(v[0],v[1]) for v in controls.values()])
        hit_points = distinct_prices([(v[0],1-v[3]/n) for v in controls.values()]+extra)
        cost = costs["block8"]
        gate = dict(kl_max=affordable_kl(1.15*cost, kl_points),
                    matches_min=ceil(n*(1-affordable_kl(1.15*cost, hit_points))-1e-10),
                    nll_max=price_at(cost,controls)["nll"])
        priced = price_arm(stats["block8"],cost,controls,extra,n)
        measured = stats["block8"]
        assert priced["passes"] == (measured["kl"]<=gate["kl_max"] and measured["matches"]>=gate["matches_min"]
                                     and measured["nll"]<=gate["nll_max"])
        paired = {}
        for arm in ("last8","global8","block_only8","native8"):
            a = rows["block8__top"][ix] == teacher
            b = rows[arm+"__top"][ix] == teacher
            paired[arm] = dict(repaired=int((a&~b).sum()), harmed=int((b&~a).sum()),
                               kl_ci95=paired_net(rows["block8__kl"][ix].astype(float)-rows[arm+"__kl"][ix], doc))
        layers = [l for r in log[1:-1] if r["domain"] == d for l in r["layers"]]
        diagnostics = {arm+"_"+str(depth):{
            field:float(np.mean([l[arm+"_"+str(depth)][field] for l in layers]))
            for field in ("residual_energy","relative_to_high","partial_vs_dense")}
                       for arm in ("block","global") for depth in (5,8)}
        domains[d] = dict(n=n,stats=stats,gate=gate,priced=priced,block8_vs=paired,sampled_layer_means=diagnostics)
    audits = [l for r in log[1:-1] for l in r["layers"]]
    independent = {field:max(l.get(field,0.) for l in audits) for field in ("cpu_partial_relative","cpu_projection_relative")}
    independent["max_physical_vs_dense"] = max(l["block_"+str(d)]["partial_vs_dense"] for l in audits for d in (5,8))
    print(json.dumps(dict(domains=domains,charges=charges,costs=costs,checks=independent,
                          reference_error=max(r["reference_error"] for r in log[1:-1]),
                          eight_equivalent_ceiling=costs["native8"]/costs["block8"],
                          repeated_scan_ceiling=costs["native8"]/charges["block8"]["repeated_anchor_scan_total"],
                          passes_both=all(v["priced"]["passes"] for v in domains.values()),
                          hashes={str(p):digest(p) for p in (*inputs,previous,ref,args.capture,args.rows,args.protocol,Path(__file__))}),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "rows", "evidence", "protocol"):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
