"""Audit boundary and donor arms against the previous native controls and time budgets."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


ARMS = ("native", "three", "early_drop", "donor", "early_map", "early_residual", "early_h1", "end_map")


def budget(ground, phases, n, missing):
    four = ground["native"]
    three = ground["three"]
    measured = phases["device_ms"]
    scale = four["build_s"] / sum(t["layer"] for t in measured)
    retained = n - missing
    f = retained / n
    pairs = retained * (retained + 1) / (n * (n + 1))
    fixed = min(v["directory_s"] + v["decode_s"] for v in ground.values())
    deadline = min(four["total_s"] / 1.3, three["total_s"] / 1.1)
    scenarios = {}
    for name, dense_layers in (("end", 24), ("early", 30)):
        dense = sum(t["layer"] for t in measured[:dense_layers]) * scale
        rest = measured[dense_layers:72]
        compact = sum((t["layer"] - t["aggregate"]) * f + t["aggregate"] * pairs for t in rest) * scale
        floor = dense + fixed
        scenarios[name] = dict(dense_s=dense, decode_and_directory_s=fixed, free_other_s=floor,
                               free_vs_three=three["total_s"]/floor, free_vs_four=four["total_s"]/floor,
                               compact_rate_estimate_s=compact, estimated_request_before_extra_s=floor+compact,
                               extra_budget_if_compact_at_dense_rates_s=deadline-floor-compact)
    return dict(deadline_s=deadline, phase_source=phases["name"], scenarios=scenarios)


def report(raw, reference, phases):
    trace, ref, costs = read(raw), read(reference), read(phases)
    rev, n = trace[0]["revision"], trace[0]["prefix"]
    if any(a[0]["revision"] != rev or a[0]["prefix"] != n for a in (ref, costs)):
        raise ValueError("different model or shape")
    docs = {r["name"]: r for r in ref if r["kind"] == "document"}
    control = {(r["i"], r["arm"]): r for r in ref if r["kind"] == "arm"}
    phase_rows = [r for r in costs if r["kind"] == "document"]
    decision = next(r for r in trace if r["kind"] == "decision")
    books = {}
    feasible = set(("early_map", "early_h1", "end_map"))
    residual_ok = True
    for doc in (r for r in trace if r["kind"] == "document"):
        i, name = doc["i"], doc["name"]
        local = [r for r in trace if r.get("i") == i]
        ground = {a: r for (j, a), r in control.items() if j == i}
        if any(doc[k] != docs[name][k] for k in ("labels", "char_offset", "token_sha256")):
            raise ValueError("different document")
        layout = next(r for r in local if r["kind"] == "layout")
        if [layout[k] for k in ("missing", "donors", "fit", "validation")] != [21462, 3082, 7649, 510]:
            raise ValueError("different rows or calibration")
        arms = {r["arm"]: r for r in local if r["kind"] == "arm"}
        if list(arms) != doc["arms"] or list(arms) != (decision["second"] if i else list(ARMS)):
            raise ValueError("incorrect execution order")
        stats = {}
        for arm, r in arms.items():
            if any(len(r[k]) != 64 for k in ("nll", "token_kl", "top")):
                raise ValueError("missing next-token distributions")
            kl = mean(r["token_kl"][1:])
            ne = mean(x-y for x,y in zip(r["nll"][1:], arms["native"]["nll"][1:], strict=True))
            if abs(kl-r["kl"])>1e-5 or abs(ne-r["nll_excess"])>1e-5:
                raise ValueError("different quality accounting")
            stats[arm] = dict(kl=kl, nll_excess=ne, first_kl=r["token_kl"][0],
                              top_matches=sum(x==y for x,y in zip(r["top"][1:], arms["native"]["top"][1:], strict=True)))
            if arm in ("native", "three"):
                original = ground[arm]
                diff = max(abs(x-y) for x,y in zip(r["nll"], original["nll"], strict=True))
                if diff>.02 or abs(kl-original["kl"])>.001:
                    raise ValueError("failed independent native control")
                stats[arm]["control_max_nll_abs"] = diff
        feasible.intersection_update(a for a,v in stats.items() if v["kl"]<=.02 and v["nll_excess"]<=.05)
        residual = stats["early_residual"]
        ordinary = min((a for a in ("early_map", "early_h1", "early_drop", "donor") if a in stats),
                       key=lambda a: stats[a]["kl"])
        gain = 1 - residual["kl"]/stats[ordinary]["kl"]
        residual_ok &= ("donor" in stats and residual["kl"]<=.02 and residual["nll_excess"]<=.05 and gain>=.2)
        elapsed = next(r["seconds"] for r in local if r["kind"]=="document_complete")
        if not i:
            omit = residual["kl"]>.04 and residual["kl"]>.9*stats["early_map"]["kl"]
            if decision["second"] != [a for a in ARMS if not (omit and a=="donor")] or decision["stop"] != (elapsed>165):
                raise ValueError("wrong replication rule")
        phases_used = {r["source"]:r for r in local if r["kind"]=="fit"}
        if {k:r["matrices"] for k,r in phases_used.items()} != {"early":82, "end":96}:
            raise ValueError("different head maps")
        directory = next(r for r in local if r["kind"]=="directory")
        writes = {r["arm"]:r for r in local if r["kind"]=="write"}
        if set(writes) != set(arms) - {"native","three","early_drop"}:
            raise ValueError("missing reconstruction timing")
        build_s = {a:phases_used[origin]["seconds"]+writes[a]["seconds"]
                   for a,origin in (("early_map","early"), ("early_h1","end"), ("early_residual","early"))}
        build_s["end_map"] = build_s["early_h1"] + writes["end_map"]["seconds"]
        build_s["early_residual"] += directory["seconds"]
        if "donor" in writes:
            build_s["donor"] = directory["seconds"] + writes["donor"]["seconds"]
        books[name] = dict(arms=stats, best_matched=ordinary, residual_gain=gain,
                           residual_mean_beta=writes["early_residual"]["mean_beta"], same_token_fraction=directory["same_id"],
                           diagnostic_fit_and_writes_s=build_s, book_s=elapsed,
                           budget=budget(ground, phase_rows[i], n, layout["missing"]))
    if len(books)!=(1 if decision["stop"] else 2) or trace[-1]["seconds"]>320:
        raise ValueError("resource limit or missing book")
    return dict(revision=rev, books=books, passed_ordinary=sorted(feasible) if len(books)==2 else [],
                passed_residual=residual_ok and len(books)==2, decision=decision, seconds=trace[-1]["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "reference", "phases"):
        p.add_argument(name, type=Path)
    print(json.dumps(report(**vars(p.parse_args())), indent=2))
