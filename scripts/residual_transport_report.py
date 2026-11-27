"""Audit the closed-map prices and the necessity of each measured source for stable corrections."""

import argparse
import json
from math import factorial
from pathlib import Path

import numpy as np

from anchor_jacobian_report import price, stats
from coarse_step_report import price_at
from logit_direction import digest, read
from residual_transport_price import frontier, inputs, preflight
from stable_depth_decisions import DOMAINS, align, keys, paired_net


NAMES = ("0","A","F","AF","N","AN","FN","AFN")
DEPLOY = ("physical8","carrier8","sign8","sources8","live8")


def paired(r,ix,a,b):
    d = r[a+"__kl"][ix].astype(float)-r[b+"__kl"][ix]
    h = (r[a+"__top"][ix]==r["teacher"][ix]).astype(float)-(r[b+"__top"][ix]==r["teacher"][ix])
    return dict(kl=float(d.mean()),kl_doc_ci=paired_net(d,r["document"][ix]),hit_delta=float(h.mean()),
                hit_doc_ci=paired_net(h,r["document"][ix]))


def intervention(r,ix,t):
    teacher = r["teacher"][ix]
    top = np.stack([r[f"true{v}_{t}__top"][ix]==teacher for v in NAMES])
    margin = np.stack([r[f"true{v}_{t}__margin"][ix] for v in NAMES]).astype(float)
    kl = np.stack([r[f"true{v}_{t}__kl"][ix] for v in NAMES]).astype(float)
    actors = {}
    shape = (3,len(ix))
    component = {"margin":np.zeros(shape),"hit":np.zeros(shape),"negative_kl":np.zeros(shape)}
    for j,g in enumerate(("A","F","N")):
        flag = 1<<j
        without = [m for m in range(8) if not m&flag]
        actors[g] = dict(sufficient_alone=int(top[flag].sum()),needed_with_other_two=int((top[7]&~top[7^flag]).sum()),
                         needed_in_every_successful_combination=int((top.any(0)&~top[without].any(0)).sum()))
        for mask in without:
            count = mask.bit_count()
            weight = factorial(count)*factorial(2-count)/6
            for key,values in (("margin",margin),("hit",top.astype(float)),("negative_kl",-kl)):
                component[key][j] += weight*(values[mask|flag]-values[mask])
        for key,v in component.items():
            actors[g][key] = float(v[j].mean())
    for key,values in (("margin",margin),("hit",top.astype(float)),("negative_kl",-kl)):
        np.testing.assert_allclose(component[key].sum(0),values[7]-values[0],rtol=1e-9,atol=1e-10)
    order = np.array([m.bit_count() for m in range(8)])
    smallest = np.min(np.where(top,order[:,None],4),axis=0)
    return dict(positions=len(ix),hits={v:int(top[j].sum()) for j,v in enumerate(NAMES)},
                smallest_successful_source_count={str(j):int((smallest==j).sum()) for j in range(5)},
                sources=actors,mean_margin_without=float(margin[0].mean()),mean_margin_all=float(margin[7].mean()))


def rank_profile(r,ix):
    rank = r["teacher_rank5"][ix]
    return dict(count=len(ix),second=int((rank==2).sum()),third_to_eighth=int(((rank>=3)&(rank<=8)).sum()),
                outside_eight=int((rank>8).sum()),median=float(np.median(rank)),maximum=int(rank.max()))


def main(args):
    wd = args.root/"203"
    fitfile,evfile,rawfile = [wd/n for n in ("calibration.json","eval.jsonl","positions.npz")]
    fit = json.loads(fitfile.read_text())
    fitlog,ev = read(wd/"calibration.jsonl"),read(evfile)
    first_log,first_rows = wd/"first-eval.jsonl",wd/"first-positions.npz"
    first = read(first_log)
    fees = json.loads((wd/"preflight.json").read_text())
    if (fees!=preflight(args.root) or ev[-1]["sha"]!=digest(rawfile) or first[-1]["sha"]!=digest(first_rows)
            or fitlog[-1]["calibration_sha"]!=digest(fitfile) or fit["hashes"][str(args.protocol)]!=digest(args.protocol)
            or ev[0]["hashes"][str(fitfile)]!=digest(fitfile) or fit["training_positions"]!=7680 or fit["fisher_positions"]!=1920):
        raise ValueError("Different registration, data, calibration or frozen prices")
    for log,source in ((fit,"residual_transport_fit.py"),(ev[0],"residual_transport_eval.py"),(fit,"residual_transport.py")):
        if next(v for k,v in log["hashes"].items() if k.endswith("/"+source))!=digest(Path("scripts")/source):
            raise ValueError(f"Different executed source {source}")
    prior = inputs(args.root)
    panel_file = args.root/"192"/"positions.npz"
    old_file = args.root/"202"/"positions.npz"
    panel,r,old,v1 = [dict(np.load(p,allow_pickle=False)) for p in (panel_file,rawfile,old_file,first_rows)]
    if set(r)!=set(v1):
        raise ValueError("The second replay changed the measurements")
    numerical = {}
    for k in r:
        changed = int((r[k]!=v1[k]).sum())
        if k.startswith(("trueN_","trueAN_","trueFN_","trueAFN_")):
            if k.endswith("__top"):
                numerical[k] = changed
        elif changed:
            raise ValueError(f"Numerical fix changed an unrelated arm {k}")
    ix_all = align(r,keys(panel))
    ix_old = align(old,keys(r))
    np.testing.assert_array_equal(r["teacher"][ix_all],panel["teacher_top"])
    for t in (4,5,6,8):
        for m in ("top","kl","nll"):
            np.testing.assert_array_equal(r[f"native{t}__{m}"],old[f"native{t}__{m}"][ix_old])
    for t in (6,8):
        for m in ("top","kl","nll","margin","target_kl"):
            np.testing.assert_array_equal(r[f"native{t}__{m}"],r[f"trueAFN_{t}__{m}"])
    if not np.array_equal(r["teacher_rank5"]==1,r["teacher"]==r["native5__top"]):
        raise ValueError("The rank convention differs from the model's first choice")
    valid = r["domain"]=="validation"
    for arm,v in fit["fits"].items():
        kl = float(r[arm+"8__target_kl"][valid].mean(dtype=np.float64))
        np.testing.assert_allclose(kl,min(v["validation_kl"]),rtol=0,atol=1e-7)
    pay = fees["ledger"]
    costs = dict(physical8=pay["two_matrix_cost"],carrier8=pay["one_matrix_cost"],
                 sign8=pay["two_matrix_cost"],sources8=pay["source_only_cost"],live8=pay["live_cost"])
    arms = [k[:-5] for k in r if k.endswith("__top")]
    by_domain = {}
    for d in DOMAINS:
        group = panel["domain"]==d
        ix,full = ix_all[group],np.flatnonzero(r["domain"]==d)
        y = r["teacher"][ix]
        stable = y==panel["ind_teacher"][group]
        base = y==r["native5__top"][ix]
        deep = stable&~base&(y==r["native8__top"][ix])
        six = deep&(y==r["native6__top"][ix])
        expected = prior[202]["domains"][d]["stable_five"]
        if (int(deep.sum()),int(six.sum()))!=(expected["eight_repairs"],expected["outcomes"]["native6"]["recovers_true_eight_repairs"]):
            raise ValueError("Different deep correction panel")
        measured,whole = [{a:stats(r,sel,a) for a in arms} for sel in (ix,full)]
        ctrl,hits = frontier(prior,d,len(ix))
        priced,historical = {},{}
        for a in DEPLOY:
            others = dict(ctrl)
            for b in DEPLOY:
                if b!=a:
                    v = measured[b]
                    others["203_"+b] = (costs[b],v["kl"],v["nll"],v["matches"])
            historical[a] = price(measured[a],costs[a],ctrl,hits,len(ix))
            priced[a] = price(measured[a],costs[a],others,hits,len(ix))
        info = {}
        for v in NAMES:
            a = f"true{v}_8"
            result = price(measured[a],pay["five"],ctrl,hits,len(ix))
            cap = min(result["kl_ratio"],result["hit_ratio"])*pay["five"]/1.15
            info[v] = dict(kl=measured[a]["kl"],hits=measured[a]["matches"],zero_fee_price=result,
                           maximum_total_bytes_from_kl_hits=cap,extra_above_five=cap-pay["five"],
                           nll_at_cap=price_at(cap,ctrl)["nll"])
        repairs = {}
        for a in arms:
            ok = y==r[a+"__top"][ix]
            repairs[a] = dict(shared_with_six=int((six&ok).sum()),of_deep=int((deep&ok).sum()),
                              stable_repaired=int((stable&~base&ok).sum()),stable_harmed=int((stable&base&~ok).sum()))
        pairs = {a+" minus "+b:paired(r,full,a,b) for a,b in
                 (("physical8","carrier8"),("physical8","sign8"),("physical8","sources8"),("physical8","native5"),
                  ("live8","native5"),("trueF_8","trueA_8"),("trueAF_8","native8"))}
        by_domain[d] = dict(matched_positions=len(ix),full_positions=len(full),matched=measured,whole=whole,
                            ranks_of_six_repairs=rank_profile(r,ix[six]),ranks_of_eight_repairs=rank_profile(r,ix[deep]),
                            six_in_eight=intervention(r,ix[six],6),full_eight_repairs=intervention(r,ix[deep],8),
                            matched_at_six=intervention(r,ix,6),matched_at_eight=intervention(r,ix,8),
                            recoveries=repairs,prices=priced,historical_prices=historical,oracle_source_budgets=info,paired=pairs)
    docs = [x for x in ev if x["kind"]=="document"]
    first_docs = [x for x in first if x["kind"]=="document"]
    if len(docs)!=36 or sum(v["positions"] for v in docs)!=4352 or (first[-1]["seconds"]+ev[-1]["seconds"])>150:
        raise ValueError("Incomplete or over-budget evaluation")
    checks = {f:max(r[f] for r in docs) for f in ("round_relative","reference_error","independent_defect","total_relative","lookup_round")}
    checks.update(first_additive_eight_top_differences=sum(v["restored"]["8"]["top_differences"] for v in first_docs),
                  first_additive_eight_max_kl_difference=max(v["restored"]["8"]["max_kl_difference"] for v in first_docs),
                  changed_top_by_arm=numerical,cache={v["domain"]:v["cache"] for v in docs if v["cache"]},
                  independent_fp64={v["domain"]:v["double"] for v in docs if v["double"]})
    source_cost = json.loads((wd/"source-cost.json").read_text())
    if (source_cost["certificate_sha"]!=digest(wd/"source-cost-witness.json")
            or source_cost["source_sha"]!=digest(Path("scripts/residual_source_budget.py"))):
        raise ValueError("Changed source acquisition certificate")
    files = [args.protocol,args.protocol.with_name("numerics.md"),panel_file,old_file,args.root/"202"/"capture.jsonl",
             *(wd/n for n in ("preflight.json","calibration.jsonl","calibration.json","eval.jsonl","positions.npz",
                              "first-eval.patch","first-eval.jsonl","first-positions.npz","source-cost.json","source-cost-witness.json")),
             *[Path("scripts")/(s+".py") for s in ("residual_transport","residual_transport_fit","residual_transport_eval",
                                                     "residual_transport_price","residual_transport_report","residual_source_budget")]]
    print(json.dumps(dict(domains=by_domain,fees=pay,gates={a:all(v["prices"][a]["passes"] for v in by_domain.values()) for a in DEPLOY},
                          checks=checks,oracle_source_acquisition=source_cost["domains"],
                          resources=dict(fit_seconds=fit["seconds"],fit_peak_bytes=fit["peak_bytes"],
                                                      first_eval=first[-1],stable_eval=ev[-1]),
                          hashes={str(p):digest(p) for p in files}),indent=2,allow_nan=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("protocol",type=Path)
    main(p.parse_args())
