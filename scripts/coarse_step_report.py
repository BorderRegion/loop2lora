"""Price a continued coarse step and test its effective depth on withheld continuations."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from logit_direction import digest, read
from source_additivity import min_cost
from stable_depth_decisions import DOMAINS, align, corrections, keys, paired_net


DEPTHS = (4, 5, 6, 8)
SHIFTS = (0, 1, 2, 4)


def legacy_controls(reports, d):
    first = reports[183]
    controls = {}
    def add(name, price, stats):
        controls[name] = (price, stats["kl"], stats["nll"], stats["matches"])
    for name, stats in first["domains"][d]["metrics"].items():
        if name in first["prices"] and "oracle" not in name and not name.startswith("ideal"):
            add("183_" + name, first["prices"][name], stats)
    for name, stats in reports[185]["domains"][d]["matched_panel"].items():
        add("185_" + name, reports[185]["selected_price"][name], stats)
    for name, stats in reports[186]["domains"][d]["metrics"].items():
        if name.endswith(("_unit", "_global_logit", "_global_hidden")):
            add("186_" + name, reports[185]["active_price"][name.split("_")[0]], stats)
    for n in (188, 189):
        for name, stats in reports[n]["domains"][d]["matched"]["policies"].items():
            add(f"{n}_{name}", stats["price"], stats)
    for name, stats in reports[190]["domains"][d]["stats"].items():
        price = "native8" if name.startswith("bf8") else "native4" if name.startswith("bf4") else "merged_q4_phase"
        add("190_" + name, first["prices"][price], stats)
    return controls


def price_at(cost, controls):
    fits = [(v[1], v[2], k, k, 0.) for k, v in controls.items() if v[0] <= cost]
    for (a, av), (b, bv) in combinations(sorted(controls.items(), key=lambda x: x[1][0]), 2):
        if av[0] < cost < bv[0]:
            w = (cost - av[0]) / (bv[0] - av[0])
            fits.append((av[1] + w * (bv[1] - av[1]), av[2] + w * (bv[2] - av[2]), a, b, w))
    loss, nll, a, b, w = min(fits)
    return dict(kl=loss, nll=nll, arms=[a, b], second_weight=w)


def price_arm(stats, cost, controls, extra_hits, n):
    kl_points = sorted((v[0], v[1]) for v in controls.values())
    hit_points = sorted([(v[0], 1 - v[3] / n) for v in controls.values()] + extra_hits)
    reference = price_at(cost, controls)
    kr = min_cost(stats["kl"], kl_points) / cost
    hr = min_cost(1 - stats["matches"] / n, hit_points) / cost
    return dict(bytes=cost, kl_ratio=kr, hit_ratio=hr, same_cost_best_kl=reference,
                passes=bool(kr >= 1.15 and hr >= 1.15 and stats["nll"] <= reference["nll"]))


def shift_curve(rows, mask, common):
    docs = rows["document"][mask]
    out = {}
    for t in DEPTHS:
        loss = {s: rows[f"shift_{t}_{s}"][mask].astype(np.float64) for s in SHIFTS}
        avg = {s: float(v.mean()) for s, v in loss.items()}
        best = min(SHIFTS, key=avg.get)
        out[t] = dict(kl=avg, best=best, common_minus_zero_ci95=paired_net(loss[common] - loss[0], docs),
                      common_excess_over_best=avg[common] - avg[best])
    return out


def main(args):
    cap = read(args.capture)
    if cap[-1]["rows_sha"] != digest(args.rows) or cap[0]["hashes"][str(args.protocol)] != digest(args.protocol):
        raise ValueError("Continuation capture or protocol changed")
    reports, paths = {}, []
    for n in (183, 185, 186, 188, 189, 190, 191, 192):
        path = args.evidence / str(n) / "summary.json"
        paths.append(path)
        reports[n] = json.loads(path.read_text())
    if reports[192]["hashes"][str(args.stable)] != digest(args.stable):
        raise ValueError("Two-seed identity table changed")
    rows, stable = np.load(args.rows, allow_pickle=False), np.load(args.stable, allow_pickle=False)
    validation = rows["domain"] == "validation"
    common = min(SHIFTS, key=lambda s: rows[f"shift_4_{s}"][validation].mean(dtype=np.float64))
    domains, all_gates = {}, {}
    prices = reports[183]["prices"]
    arms = [key[:-5] for key in rows if key.endswith("__top")]
    for d in DOMAINS:
        ix = rows["domain"] == d
        n = int(ix.sum())
        rowkeys = keys({k: rows[k][ix] for k in ("domain", "document", "position")})
        prior = align(stable, rowkeys)
        base, teacher, other = (stable[k][prior] for k in ("base", "teacher_top", "ind_teacher"))
        labels, docs = rows["target"][ix], rows["document"][ix]
        for a, b in ((teacher, rows["teacher"][ix]), (base, rows["M_phase_4__top"][ix]), (labels, stable["target"][prior])):
            np.testing.assert_array_equal(a, b)
        stats = {}
        for arm in arms:
            top = rows[arm + "__top"][ix]
            result = corrections(top, base, teacher, other, labels, docs)
            result.update(kl=float(rows[arm + "__kl"][ix].mean(dtype=np.float64)),
                          nll=float(rows[arm + "__nll"][ix].mean(dtype=np.float64)))
            stats[arm] = result
        legacy = legacy_controls(reports, d)
        extra_hits = [(v["price"], 1 - v["actual_hits"] / n) for v in reports[191]["domains"][d]["sources"].values()]
        fixed = legacy.copy()
        for arm, result in stats.items():
            if not arm.startswith("M4U_"):
                t = int(arm.split("_")[-1])
                fixed[arm] = (prices[f"q4_{t}"], result["kl"], result["nll"], result["matches"])
        priced = {}
        for t in (5, 6, 8):
            arm = f"M4U_{t}"
            priced[arm] = price_arm(stats[arm], prices[f"q4_{t}"], fixed, extra_hits, n)
            all_gates.setdefault(t, []).append(priced[arm]["passes"])
            if t in (6, 8):
                reverse = f"U{t-4}M_{t}"
                gap = rows[arm + "__kl"][ix].astype(np.float64) - rows[reverse + "__kl"][ix]
                priced[arm]["forward_minus_reverse_kl_ci95"] = paired_net(gap, docs)
        dense = {arm: price_arm(stats[arm], prices[f"q4_{arm.split('_')[-1]}"], legacy, extra_hits, n)
                 for arm in arms if arm.startswith(("M_phase", "M_unit", "U_phase"))}
        domains[d] = dict(n=n, stats=stats, shift=shift_curve(rows, ix, common), mixed_cost=priced,
                          new_dense_vs_previous=dense)
    print(json.dumps(dict(revision=cap[0]["revision"], wiki_revision=cap[0]["wiki_revision"],
                         common_shift=common, validation=shift_curve(rows, validation, common), domains=domains,
                         passing_depths=[t for t, gates in all_gates.items() if all(gates)],
                         hashes={str(p): digest(p) for p in (*paths, args.capture, args.rows, args.stable,
                                                                args.protocol, Path(__file__))}), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "rows", "stable", "evidence", "protocol"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
