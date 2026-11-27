"""Compare deployed coarse states to native depth/bit choices and paired future responses."""

import argparse
import json
from pathlib import Path

import numpy as np

from coarse_step_report import legacy_controls, price_arm
from logit_direction import digest, read
from stable_depth_decisions import DOMAINS, align, corrections, keys, paired_net


ARMS = ("shallow", "ridge", "self_end", "past_end", "self_future", "past_future",
        "past_end_shift", "past_future_shift", "deep")


def means(rows, ix, arm):
    result = {}
    for j in range(3):
        stem = f"{arm}_{j}__"
        top = rows[stem+"top"][ix]
        result[j] = {key: float(rows[stem+key][ix].mean(dtype=np.float64)) for key in ("kl", "nll", "future_kl")}
        result[j].update(matches=int((top == rows["teacher"][ix]).sum()),
                         future_matches=int((top == rows[f"teacher{j}"][ix]).sum()), text=int((top == rows["target"][ix]).sum()))
    return result


def main(args):
    cap, fit, ev = [read(p) for p in (args.capture, args.fit, args.eval)]
    if (ev[-1]["rows_sha"] != digest(args.rows) or ev[0]["hashes"][str(args.fit)] != digest(args.fit)
            or fit[0]["hashes"][str(args.capture)] != digest(args.capture)
            or cap[0]["hashes"][str(args.protocol)] != digest(args.protocol)):
        raise ValueError("Changed experimental evidence")
    paths = {n: args.evidence / str(n) / "summary.json" for n in (183,185,186,188,189,190,191,192,193,194,195)}
    reports = {n: json.loads(path.read_text()) for n, path in paths.items()}
    stable_path = args.evidence/"192"/"positions.npz"
    if reports[192]["hashes"][str(stable_path)] != digest(stable_path):
        raise ValueError("Stable teacher choices changed")
    stable = np.load(stable_path, allow_pickle=False)
    with np.load(args.rows, allow_pickle=False) as f:
        rows = {k: f[k] for k in f}
    aligned = align(rows, keys(stable))
    for k, ref in (("teacher","teacher_top"),("target","target"),("shallow_0__top","base")):
        np.testing.assert_array_equal(rows[k][aligned], stable[ref])
    group_bytes = 2 * (55*288*96 + 5280 + 1)
    prices = reports[183]["prices"]
    full = fit[0]["cost_bytes"]
    selected = {r["arm"]: r for r in fit if r["kind"] == "selected"}
    validation = rows["domain"] == "validation"
    for arm, r in selected.items():
        score = means(rows, validation, arm)[0]
        if abs(score["kl"] - r["validation"]["original_kl"]) > 2e-5 or score["matches"] != r["validation"]["matches"]:
            raise ValueError("Different validation-selected coarse state")
    curves = {arm: [dict(epoch=r["epoch"], validation=r["validation"], train=r["train_by_future"])
                    for r in fit if r.get("arm") == arm and r["kind"] == "epoch"] for arm in selected}
    domains = {}
    for d in DOMAINS:
        use = stable["domain"] == d
        ix = aligned[use]
        stats = {arm: means(rows, ix, arm) for arm in ARMS}
        allpos = rows["domain"] == d
        whole = {arm: means(rows, allpos, arm) for arm in ARMS}
        docs = rows["document"][ix]
        controls = legacy_controls(reports, d)
        for a, v in reports[193]["domains"][d]["stats"].items():
            controls["193_"+a] = (prices["q4_"+a.split("_")[-1]], v["kl"], v["nll"], v["matches"])
        for a in ("shallow", "deep", "old_own_coda"):
            v = reports[195]["domains"][d]["stats"][a]
            controls["195_"+a] = (prices["q4_4" if a == "shallow" else "q4_6"], v["kl"], v["nll"], v["matches"])
        extras = [(v["price"], 1 - v["actual_hits"]/len(ix)) for v in reports[191]["domains"][d]["sources"].values()]
        priced, paired, repairs = {}, {}, {}
        for arm in ("ridge", *selected):
            cost = group_bytes if arm == "ridge" or selected[arm]["epoch"] == 0 else full
            priced[arm] = price_arm(stats[arm][0], prices["q4_4"]+cost, controls, extras, len(ix))
            repairs[arm] = corrections(rows[arm+"_0__top"][ix], stable["base"][use], stable["teacher_top"][use],
                                       stable["ind_teacher"][use], stable["target"][use], docs)
        for a, b in (("past_future","past_end"), ("past_future","self_future"), ("past_future","past_future_shift"),
                     ("ridge","shallow")):
            paired[a+"_minus_"+b] = {j: paired_net(rows[f"{a}_{j}__future_kl"][ix].astype(np.float64)
                                                   - rows[f"{b}_{j}__future_kl"][ix], docs) for j in range(3)}
        state = {a: float(rows[a+"__state_mse"][ix].mean(dtype=np.float64)) for a in ARMS if a != "deep"}
        domains[d] = dict(matched=stats, whole=whole, priced=priced, stable=repairs, paired_future_ci95=paired, state_mse=state)
    print(json.dumps(dict(domains=domains, selected={a: r["epoch"] for a,r in selected.items()}, curves=curves,
              grouped_bytes=group_bytes, full_bytes=full, full_code_bytes_per_historical_token=1760,
              separate_extra_anchor_k_bytes_per_historical_token=10560,
              pure_six_equivalent_max_ratio_full=prices["q4_6"]/(prices["q4_4"]+full),
              passed=[a for a in selected if all(domains[d]["priced"][a]["passes"] for d in DOMAINS)],
              hashes={str(p): digest(p) for p in (*paths.values(), stable_path, args.capture, args.fit, args.eval,
                                             args.rows, args.protocol, Path(__file__))}), indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("capture","fit","eval","rows","evidence","protocol"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
