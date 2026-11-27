"""Audit the nested decoders, price their causal replays and bound selection from the measured endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from anchor_jacobian_report import price, stats
from logit_direction import digest, read
from residual_transport_report import paired
from sampled_completion_price import completion_cost
from sampled_core_price import controls, preflight
from stable_depth_decisions import DOMAINS, align, keys


def files_checked(record):
    for name,sha in record["hashes"].items():
        p = Path(name)
        if p.is_absolute():
            p = Path("scripts")/p.name
        if digest(p)!=sha:
            raise ValueError(f"Recorded input or executed source changed: {name}")


def stage_summary(d,logs):
    sums = {}
    for variant,log in logs.items():
        for rec in log:
            if rec.get("domain")!=d:
                continue
            for sites in rec["stage"].values():
                for i,values in enumerate(sites):
                    branch = "attention" if i%2==0 else "ffn"
                    b = sums.setdefault((variant,branch),{})
                    for metric,value in values.items():
                        b[metric] = b.get(metric,0.)+value
    out = {}
    for branch in ("attention","ffn"):
        n,w = sums["narrow",branch],sums["wide",branch]
        np.testing.assert_allclose(n["write_motion"],w["motion"],rtol=1e-5)
        out[branch] = dict(input_fraction=1-n["pre_error"]/n["pre_motion"],
                           narrow_basis_fraction=1-n["basis_error"]/n["write_motion"],
                           narrow_fitted_fraction=1-n["fitted_error"]/n["write_motion"],
                           narrow_columns_fraction=1-n["column_error"]/n["write_motion"],
                           wide_fitted_fraction=1-w["replay_error"]/w["motion"],
                           wide_columns_fraction=1-w["original_columns_error"]/w["motion"],
                           inside_motion_fraction=w["inside_motion"]/w["motion"],
                           inside_recovered_per_total=(w["inside_motion"]-w["inside_error"])/w["motion"],
                           outside_recovered_per_total=(w["outside_motion"]-w["outside_error"])/w["motion"],
                           raw_wide_fraction=1-w["total_error"]/w["motion"])
    return out


def selector(rows,ix,arms,fee,ctrl,extra):
    """Exact per-metric envelope when choosing one complete measured output per position."""
    hit = np.stack([rows[a+"__top"][ix]==rows["teacher"][ix] for a in arms])
    measured = dict(matches=int(hit.any(axis=0).sum()))
    for field in ("kl","nll"):
        losses = np.stack([rows[a+"__"+field][ix] for a in arms])
        best = losses.min(axis=0)
        # An independent streaming reduction does not depend on stacking order or tie choice.
        check = np.array([min(float(rows[a+"__"+field][i]) for a in reversed(arms)) for i in ix])
        np.testing.assert_array_equal(best,check)
        measured[field] = float(best.mean(dtype=np.float64))
    return dict(arms=arms,independent_extrema=measured,at_free_selection=price(measured,fee,ctrl,extra,len(ix)))


def summary(root):
    folder = root/"204"
    narrow,wide = [json.loads((folder/p).read_text()) for p in ("fit.json","full-width-fit.json")]
    logs = {k:read(folder/p) for k,p in (("narrow","eval.jsonl"),("wide","full-width-eval.jsonl"))}
    for record in (narrow,wide,logs["narrow"][0],logs["wide"][0]):
        files_checked(record)
    pre,fullpre = [json.loads((folder/p).read_text()) for p in ("preflight.json","full-width-preflight.json")]
    if pre!=preflight(root) or fullpre!=completion_cost(root):
        raise ValueError("Prices or preregistered comparators changed")
    raw = {}
    for k,name in (("narrow","positions.npz"),("wide","full-width-positions.npz")):
        p = folder/name
        if logs[k][-1]["sha"]!=digest(p) or logs[k][-1]["positions"]!=4352:
            raise ValueError("Incomplete or revised raw data")
        raw[k] = dict(np.load(p,allow_pickle=False))
    r = dict(raw["narrow"])
    for k,v in raw["wide"].items():
        if k in r:
            np.testing.assert_array_equal(r[k],v)
        r[k] = v
    old = dict(np.load(root/"203"/"positions.npz",allow_pickle=False))
    old_index = align(old,keys(r))
    for k in ("teacher","target","challenger",*[f"native{t}__{f}" for t in (5,6,8) for f in ("top","kl","nll")]):
        np.testing.assert_array_equal(r[k],old[k][old_index])
    for t in (6,8):
        for f in ("top","kl","nll","margin","target_kl","state_mse"):
            np.testing.assert_array_equal(r[f"true_writes{t}__{f}"],r[f"native{t}__{f}"])
    validation = r["domain"]=="validation"
    selected = logs["narrow"][0]
    np.testing.assert_allclose(r["joint8__target_kl"][validation].mean(dtype=np.float64),selected["valid"][2],atol=1e-7,rtol=0)
    docs = read(root/"202"/"capture.jsonl")[1:-1]
    expected = [(a["domain"],a["i"],a["token_sha"],a["positions"]) for a in docs if a["domain"]!="fit"]
    checks = {}
    for k,log in logs.items():
        observed = [(a["domain"],a["i"],a["token_sha"],a["positions"]) for a in log[1:-1]]
        if expected!=observed:
            raise ValueError("Document sample differs")
        checks[k] = {a["domain"]:a["checks"] for a in log if a.get("checks")}
        if (len(checks[k])!=3 or any(a["late_heads"]!=8 or a["bytes"]!=711936 or a["greedy_matches"]!=9
                                     or a["zero_change_state_relative"]!=0 for a in checks[k].values())):
            raise ValueError("Unexpected cache or stationary-anchor behavior")
    if (int(validation.sum())!=768 or narrow["depth_pairs"]!=wide["pairs"] or wide["pairs"]!=23040
            or narrow["weights_sha"]!=digest(folder/"weights.pt") or selected["gain"]!=1
            or logs["wide"][0]["dense_sha"]!=wide["dense_sha"]):
        raise ValueError("Different fit, selection or source response")
    prior,history = controls(root)
    panel = dict(np.load(root/"192"/"positions.npz",allow_pickle=False))
    match = align(r,keys(panel))
    np.testing.assert_array_equal(r["teacher"][match],panel["teacher_top"])
    by_domain = {}
    arms = [k[:-5] for k in r if k.endswith("__top")]
    for d in DOMAINS:
        mask = panel["domain"]==d
        ix,held = match[mask],np.flatnonzero(r["domain"]==d)
        y = r["teacher"][ix]
        rank = old["teacher_rank5"][old_index[ix]]
        stable = y==panel["ind_teacher"][mask]
        hit5 = y==r["native5__top"][ix]
        deep = stable&~hit5&(y==r["native8__top"][ix])
        six = deep&(y==r["native6__top"][ix])
        expected = prior[202]["domains"][d]["stable_five"]
        if (deep.sum(),six.sum())!=(expected["eight_repairs"],expected["outcomes"]["native6"]["recovers_true_eight_repairs"]):
            raise ValueError("Different stable depth cohort")
        measured,whole = [{a:stats(r,i,a) for a in arms} for i in (ix,held)]
        for a in arms:
            whole[a]["target_kl"] = float(r[a+"__target_kl"][held].mean(dtype=np.float64))
        ctrl,extra = history[d]
        fees = pre[d]["ledger"]["costs"]|fullpre[d]["costs"]
        prices = {}
        for a,fee in fees.items():
            others = dict(ctrl)
            for b,f in fees.items():
                if b!=a:
                    v = measured[b]
                    others[b] = f,v["kl"],v["nll"],v["matches"]
            prices[a] = price(measured[a],fee,others,extra,len(ix))
        repairs = {}
        for a in arms:
            hit = y==r[a+"__top"][ix]
            repairs[a] = dict(of_eight=int((deep&hit).sum()),of_six=int((six&hit).sum()),
                              of_eight_rank_two=int((deep&hit&(rank==2)).sum()),
                              of_six_rank_two=int((six&hit&(rank==2)).sum()),
                              stable_repaired=int((stable&~hit5&hit).sum()),stable_harmed=int((stable&hit5&~hit).sum()))
        pairs = (("joint8","native5"),("wide8","joint8"),("wide_true_samples8","true_samples8"),
                 ("wide_true_samples8","wide8"),("rows8","joint8"),("wide_rows8","wide8"),
                 ("joint8","columns8"),("joint8","attention8"),("joint8","ffn8"))
        endpoints = ["native5"]+[a[:-1]+str(t) for a in fees for t in (6,8)]
        privileged = endpoints+[a+str(t) for a in ("true_samples","true_projected","wide_true_samples") for t in (6,8)]
        five = pre[d]["ledger"]["base"]
        by_domain[d] = dict(matched_count=len(ix),held_count=len(held),matched=measured,whole=whole,
                            paired_per_held_doc={a+" minus "+b:paired(r,held,a,b) for a,b in pairs},
                            corrections=repairs,prices=prices,stage=stage_summary(d,logs),
                            selector_live=selector(r,ix,endpoints,five,ctrl,extra),
                            selector_plus_privileged=selector(r,ix,privileged,five,ctrl,extra))
    files = [root/"192"/"positions.npz", root/"202"/"capture.jsonl",root/"203"/"positions.npz",
             *sorted(folder.glob("*.jsonl")),*sorted(folder.glob("*.npz")),folder/"weights.pt",
             *(folder/n for n in ("preflight.json","full-width-preflight.json","selected-layout.json","fit.json","full-width-fit.json")),
             *(Path("experiments/204-anchored-sampled-core")/n for n in ("protocol.md","output-space.md")),
             *sorted(Path("scripts").glob("sampled_core*.py")),*sorted(Path("scripts").glob("sampled_completion*.py")),
             folder/"fallback-bound.json",folder/"fallback-witness.json",Path("scripts/sampled_fallback_bound.py")]
    fallback = json.loads((folder/"fallback-bound.json").read_text())
    if (fallback["witness_sha"]!=digest(folder/"fallback-witness.json") or fallback["source_sha"]!=digest(files[-1])
            or fallback["verifier_sha"]!=digest(Path("scripts/residual_source_budget.py"))):
        raise ValueError("Changed adaptive fallback evidence")
    return dict(domains=by_domain,full_fallback={d:{k:v[k] for k in ("stock_eight_ratio_upper","matched_native_selector_ratio_upper")}
                                                 for d,v in fallback["domains"].items()},
                all_gates={a:all(v["prices"][a]["passes"] for v in by_domain.values()) for a in fees},
                seconds=[narrow["seconds"],logs["narrow"][-1]["seconds"],wide["seconds"],logs["wide"][-1]["seconds"]],
                max_peak_bytes=max(narrow["peak_bytes"],wide["peak_bytes"],*(log[-1]["peak_bytes"] for log in logs.values())),
                cache_checks=checks,hashes={str(p):digest(p) for p in files})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(summary(parser.parse_args().root),indent=2,allow_nan=False))
