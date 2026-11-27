"""Report calibrated and teacher-chosen step sizes for the deployable kernel measurements."""

import argparse
import json
from pathlib import Path

import numpy as np

from coda_margin_dynamics import DOMAINS, common_policy, metrics
from logit_direction import digest, read
from source_additivity import min_cost


def run(args):
    raw = read(args.raw)
    ref = read(args.reference)
    base = json.loads(args.transport.read_text())
    setup, fit = raw[:2]
    all_docs = [r for r in raw if r["kind"] == "document"]
    panel = {r["index"]: r for r in ref if r["kind"] == "document"}
    if (raw[-1]["kind"] != "complete" or [r["index"] for r in all_docs] != list(range(12, 32))
            or setup["hashes"]["reference"] != digest(args.reference) or setup["hashes"]["previous"] != base["hashes"]["raw"]
            or setup["script_sha256"] != digest(args.capture) or setup["hashes"]["protocol"] != digest(args.protocol)
            or fit["docs"] != [panel[i]["token_sha256"] for i in range(12)]
            or any(r["token_sha256"] != panel[r["index"]]["token_sha256"] for r in all_docs)):
        raise ValueError("capture or fold assignment changed")
    ordinary = [n for n in base["dense_bytes"] if n.startswith(("native", "late"))] + ["cal5"]
    prices = dict(base["dense_bytes"])
    sensor_price = fit["physical_matrix_bytes"]
    actual, selected, val_scores, active = [], {}, {}, {}
    for sense in ("prelude", "fresh", "self"):
        extra = 0 if sense == "prelude" else sensor_price
        for aim in ("past", "sign", "state"):
            name = sense+"_"+aim
            steps = ["own", *(name+"_"+str(s) for s in (.25,.5,1.))]
            val = [float(np.mean([r["scores"][k]["kl"] for r in all_docs[:4]])) for k in steps]
            index = int(np.argmin(val))
            selected[name] = steps[index]
            val_scores[name] = val
            cost = (prices["own"] + extra + fit["target_bank_bytes"] + fit["input_bytes_per_modality"] *
                    (1 if sense == "prelude" else 2) + (0 if aim=="state" else 64*4))
            active[name] = cost
            prices[name] = cost if index else prices["own"]
            prices["oracle_"+name] = cost
            actual.append(name)
    for n in ("first_attention", "first_self"):
        prices[n] = prices["late4"] + sensor_price
    prices["free_menu"] = prices["late4"]
    tested = actual + ["oracle_"+n for n in actual] + ["first_attention", "first_self", "free_menu"]
    stats = {d: dict(base["domains"][d]) for d in DOMAINS}
    ratios, intervals = {}, {}
    for domain in DOMAINS:
        rows = [r for r in all_docs if r["corpus"] == domain]
        teacher = np.concatenate([panel[r["index"]]["native"]["native8"]["chosen"] for r in rows])
        raw_names = [k for k in rows[0]["scores"] if k != "given4"]
        def score(name):
            if name == "late4":
                return {k: np.array([panel[r["index"]]["native"][name][k] for r in rows]) for k in ("kl","nll","chosen")}
            return {k: np.array([r["scores"][name][k] for r in rows]) for k in ("kl","nll","chosen")}
        data = {n: score(n) for n in [*raw_names,"late4"]}
        def best(names):
            names = list(names)
            kl = np.stack([data[n]["kl"] for n in names])
            idx = kl.argmin(axis=0)
            return {k: np.take_along_axis(np.stack([data[n][k] for n in names]),idx[None],axis=0)[0] for k in data["own"]}
        result = {n: data[key] for n, key in selected.items()}
        for n in actual:
            result["oracle_"+n] = best(["own", *(n+"_"+str(s) for s in (.25,.5,1.))])
        result.update({n: data[n] for n in ("first_attention","first_self")})
        result["free_menu"] = best(["late4", *raw_names])
        ratios[domain] = {}
        for n, values in result.items():
            stats[domain][n] = metrics({k: a.ravel() for k, a in values.items()}, teacher)
            ratios[domain][n] = min_cost(stats[domain][n]["kl"], base["ordinary_curve_GB"][domain])*1e9/prices[n]
        intervals[domain]={}
        boot = np.random.default_rng(168010).integers(0, 8, (4096, 8))
        for n, control in (("fresh_past","self_past"),("prelude_past","prelude_sign"),("fresh_state","self_state")):
            mean=(result[control]["kl"]-result[n]["kl"]).mean(1)
            bounds=np.quantile(mean[boot].mean(1), [.025,.975])
            intervals[domain][n+"_over_"+control]=[float(mean.mean()),*bounds.tolist()]
    common = {n:common_policy(stats,prices,ordinary,n) for n in tested}
    return dict(revision=setup["revision"], wiki_revision=setup["wiki_revision"], hashes={
        n:digest(getattr(args,n)) for n in ("raw","reference","transport","protocol","capture")},
        seconds=raw[-1]["seconds"], calibration=fit, validation_mean_kl=val_scores, selected=selected,
        prices=prices, active_kernel_bytes=active, domains=stats, equal_kl_ratios=ratios,
        common_six_metrics=common, paired_intervals=intervals,
        direct_sensor_max=max(r["audit"]["direct_relative"] for r in all_docs))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("raw","transport","reference","protocol","capture"):
        p.add_argument(field, type=Path)
    print(json.dumps(run(p.parse_args()), separators=(",",":"), allow_nan=False))
