"""Account for strict past and current-state effects on the registered two-loop target."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest, read
from stable_depth_decisions import DOMAINS, align, corrections, keys, paired_net


def factorial(rows, ix, docs, names):
    base, current, past, both = [rows[k + "__kl"][ix].astype(np.float64) for k in names]
    a, b, joint = base - current, base - past, base - both
    interaction = joint - a - b
    return dict(arms=names, first_alone=float(a.mean()), second_alone=float(b.mean()),
                joint=float(joint.mean()), interaction=float(interaction.mean()),
                first_shapley=float((a + .5 * interaction).mean()), second_shapley=float((b + .5 * interaction).mean()),
                first_vs_second_ci95=paired_net(a - b, docs))


def main(args):
    cap = read(args.manifest)
    budget = json.loads(args.design.read_text())
    if cap[-1]["rows_sha"] != digest(args.rows) or cap[0]["hashes"][str(args.protocol)] != digest(args.protocol):
        raise ValueError("History capture is incomplete or changed")
    if json.loads((args.stable.parent / "summary.json").read_text())["hashes"][str(args.stable)] != digest(args.stable):
        raise ValueError("Stable classes changed")
    rows = np.load(args.rows, allow_pickle=False)
    stable = np.load(args.stable, allow_pickle=False)
    order = align(stable, keys(rows))
    for a, b in (("teacher", "teacher_top"), ("target", "target"), ("shallow__top", "base")):
        np.testing.assert_array_equal(rows[a], stable[b][order])
    domains = {}
    for d in DOMAINS:
        ix = rows["domain"] == d
        docs = rows["document"][ix]
        teacher, labels, base = (rows[k][ix] for k in ("teacher", "target", "shallow__top"))
        ind = stable["ind_teacher"][order[ix]]
        stats = {}
        for key in rows:
            if not key.endswith("__top"):
                continue
            arm = key[:-5]
            r = corrections(rows[key][ix], base, teacher, ind, labels, docs)
            kl = rows[arm + "__kl"][ix].astype(np.float64)
            r.update(kl=float(kl.mean()), nll=float(rows[arm + "__nll"][ix].mean(dtype=np.float64)),
                     kl_minus_deep_ci95=paired_net(kl - rows["deep__kl"][ix], docs))
            stats[arm] = r
        full, shallow, old = (stats[a] for a in ("deep", "shallow", "old_own_coda"))
        thresholds = next(x for x in budget["domains"][d]["budget"]["requirements"] if x["side_bytes"] == 64e6)
        gate = (old["kl"] <= thresholds["required_kl"] and old["matches"] >= thresholds["fixed_policy_integer_matches"]
                and old["nll"] <= thresholds["same_cost_reference_nll"])
        domains[d] = dict(stats=stats, old_with_64MB_passes=gate,
            old_fraction_of_real_kl_gain=(shallow["kl"]-old["kl"]) / (shallow["kl"]-full["kl"]),
            old_fraction_of_real_match_gain=(old["matches"]-shallow["matches"]) / (full["matches"]-shallow["matches"]),
            coda_factorial=factorial(rows, ix, docs, ["shallow", "deep_shallow_coda", "shallow_deep_coda", "deep"]),
            core_factorial=factorial(rows, ix, docs, ["old_own_coda", "new_k_own_coda", "new_v_own_coda", "deep"]))
    audit = [item for doc in cap[1:-1] for item in doc["direct_prefix_checks"]]
    print(json.dumps(dict(domains=domains, old_passes_both=all(v["old_with_64MB_passes"] for v in domains.values()),
                         same_source_max_error=max(doc["native_error"] for doc in cap[1:-1]),
                         direct_prefix_audits=len(audit), direct_prefix_max_delta=max(v["delta"] for v in audit),
                         direct_prefix_max_output=max(v["output"] for v in audit),
                         hashes={str(p): digest(p) for p in (args.manifest, args.rows, args.stable,
                                                            args.design, args.protocol, Path(__file__))}),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "rows", "stable", "design", "protocol"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
