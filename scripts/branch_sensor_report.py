"""Reconstruct the dual-view corrections and match their quality to existing prices."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from anchor_jacobian_report import price, stats
from branch_sensor_price import frontier
from logit_direction import digest, read
from residual_transport_report import paired
from stable_depth_decisions import DOMAINS, align, keys, paired_net


def check_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Archived file changed: {path}")


def reconstruct(rows, tables):
    error = 0.
    readings = 0
    table_error = 0.
    for addr in ("dual_mean", "dual_risk"):
        s, z, u, mass = [rows[addr + "__" + k] for k in ("s", "z", "u", "qmass")]
        for arm, updated in ((addr, z), (addr + "_true", u)):
            dl = np.logaddexp(0., -s) - np.logaddexp(0., -updated)
            dr = np.logaddexp(0., s) - np.logaddexp(0., updated)
            delta = (mass * (expit(u) * dl + expit(-u) * dr)).sum(axis=1)
            error = max(error, float(np.abs(rows["source__kl"] - delta - rows[arm + "__kl"]).max()))
        for i, d in enumerate(rows["domain"]):
            _, live, keep = np.intersect1d(rows[addr + "__node"][i], rows["retained_node"][i],
                                           assume_unique=True, return_indices=True)
            if len(keep):
                code = rows["retained_dual"][i, keep]
                rat = tables[d + "__dual"][:2, code].astype(float)
                rebuilt = s[i, live] + np.log(rat[0] / rat[1])
                table_error = max(table_error, float(np.abs(rebuilt - z[i, live]).max()))
                readings += len(code)
    if max(error, table_error) > 3e-10 or readings == 0:
        raise ArithmeticError("Archived leaf KL or compiled table disagrees with measured results")
    return {"max_kl_error": error, "overlapping_table_lookups": readings, "max_table_error": table_error}


def main(root):
    folder = root / "206"
    log = read(folder / "run.jsonl")
    if log[-1]["kind"] != "complete" or log[-1]["positions"] != 896:
        raise ValueError("Incomplete run")
    for name, sha in log[0]["hashes"].items():
        path = Path(name)
        if path.is_absolute() and path.parent.name == "scripts":
            path = Path("scripts") / path.name
        check_digest(path, sha)
    for name, sha in log[-1]["hashes"].items():
        check_digest(folder / name, sha)
    certificate = json.loads((folder / "certificate.json").read_text())
    for name, sha in certificate["hashes"].items():
        check_digest(Path(name), sha)
    earlier = root / "192" / "positions.npz"
    cohort = root / "203" / "positions.npz"
    with (np.load(folder / "positions.npz", allow_pickle=False) as archive,
          np.load(folder / "tables.npz", allow_pickle=False) as tf,
          np.load(earlier, allow_pickle=False) as seed, np.load(cohort, allow_pickle=False) as traced):
        r = dict(archive)
        checks = reconstruct(r, tf)
        seed_order, trace_order = (align(x, keys(r)) for x in (seed, traced))
        for source, at, key in ((seed, seed_order, "teacher_top"), (traced, trace_order, "teacher")):
            np.testing.assert_array_equal(source[key][at], r["teacher"])
            np.testing.assert_array_equal(source["target"][at], r["target"])
        independent = seed["ind_teacher"][seed_order]
        native = {k: seed["q4_" + str(k)][seed_order] for k in (4, 5, 6, 8)}
        np.testing.assert_array_equal(native[5], traced["native5__top"][trace_order])
    costs = json.loads((folder / "preflight.json").read_text())
    _, past, _ = frontier(root)
    arms = [k[:-5] for k in r if k.endswith("__top")]
    domains = {}
    for d in DOMAINS:
        ix = np.flatnonzero(r["domain"] == d)
        metrics = {a: stats(r, ix, a) for a in arms}
        ctrl, extra = past[d]
        prices = {}
        for a in arms:
            if a in ("source", "absolute"):
                continue
            fee = costs[d]["single" if a.startswith("single_") else "dual"]
            prices[a] = price(metrics[a], fee, ctrl, extra, len(ix))
        y = r["teacher"][ix]
        stable = independent[ix] == y
        shallow, source = native[4][ix] == y, r["source__top"][ix] == y
        deep = stable & (native[5][ix] != y) & (native[8][ix] == y)
        six = deep & (native[6][ix] == y)
        corrections = {}
        for a in arms:
            ok = r[a + "__top"][ix] == y
            corrections[a] = dict(four_repaired=int((stable & ~shallow & ok).sum()),
                                  four_harmed=int((stable & shallow & ~ok).sum()),
                                  source_repaired=int((stable & ~source & ok).sum()),
                                  source_harmed=int((stable & source & ~ok).sum()),
                                  of_eight=int((deep & ok).sum()), of_six=int((six & ok).sum()))
        comparisons = [(a, b) for a in ("dual_mean", "dual_risk") for b in
                       ("source", a.replace("dual", "single"), a.replace("dual", "sham"))]
        comparisons += [("dual_risk_true", "single_risk_true"), ("dual_risk_true", "sham_risk_true")]
        pair_groups = r["document"][ix] // 2
        swapped = {
            a + "_minus_" + b: paired_net(r[a + "__kl"][ix] - r[b + "__kl"][ix], pair_groups)
            for a, b in comparisons if b.startswith("sham_")
        }
        maximum = metrics["source"]["kl"] - metrics["free"]["kl"]
        privileged = {a: (metrics["source"]["kl"] - metrics[a]["kl"]) / maximum
                      for a in ("dual_mean_true", "dual_risk_true", "dual_best_value", "dual_best_sign")}
        for a in ("single", "dual", "sham"):
            if abs(certificate["domains"][d][a]["unconstrained_best_kl"] - metrics["free"]["kl"]) > 2e-10:
                raise ArithmeticError("Unconstrained bound differs from free leaf interventions")
        domains[d] = dict(positions=len(ix), documents=len(np.unique(r["document"][ix])), eight=int(deep.sum()),
                          six=int(six.sum()), metrics=metrics, prices=prices, corrections=corrections,
                          fraction_of_free_gain=privileged,
                          donor_pair_kl_ci=swapped,
                          paired={a + "_minus_" + b: paired(r, ix, a, b) for a, b in comparisons})
    if sum(x["eight"] for x in domains.values()) != 181 or sum(x["six"] for x in domains.values()) != 82:
        raise ValueError("Independently seeded correction cohorts changed")
    paths = [earlier, cohort, root / "205" / "summary.json", root / "183" / "capture.jsonl",
             *[folder / k for k in ("preflight.json", "run.jsonl", "tables.npz", "positions.npz", "certificate.json", "witness.npz")],
             Path("experiments/206-branch-sensor/protocol.md"), *sorted(Path("scripts").glob("branch_sensor*.py"))]
    return dict(domains=domains, cross_checks=checks,
                actual_gates={a: all(v["prices"][a]["passes"] for v in domains.values())
                              for a in ("single_mean", "single_risk", "dual_mean", "dual_risk")},
                probe_seconds=log[-1]["seconds"], probe_peak_bytes=log[-1]["peak_bytes"],
                certificate_seconds=certificate["seconds"], certificate_peak_bytes=certificate["peak_bytes"],
                hashes={str(p): digest(p) for p in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = main(args.root)
    if args.verify:
        archived = json.loads((args.root / "206" / "summary.json").read_text())
        # libm can round the diagnostic log-ratio at the final bit differently.
        key = "max_table_error"
        check = result["cross_checks"][key]
        if abs(archived["cross_checks"][key] - check) > 3e-14:
            raise ArithmeticError("Compiled-lookup replay differs between machines")
        archived["cross_checks"][key] = check
        if result != archived:
            raise ArithmeticError("Recomputed measurements or input hashes differ")
        print("Verified paired results, prices, correction cohorts, and measurements.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
