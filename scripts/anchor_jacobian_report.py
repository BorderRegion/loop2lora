"""Audit candidate recovery and price the local-Jacobian folds on matched natural prefixes."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from block_product_report import prior_controls
from coarse_step_report import price_arm, price_at
from logit_direction import digest, read
from predictive_depth_budget import distinct_prices
from source_additivity import affordable_kl, min_cost
from stable_depth_decisions import DOMAINS, align, keys, paired_net


DIAGNOSTICS = ("defect6","defect7","defect8","frozen8_error","transferred_early","local_final",
               "displacement_alignment","one_lane_jd_error")
COMPARED = ("lane8","frozen6","frozen7","frozen8","last_refresh8","recenter_old8","recenter_fresh8")


def stats(rows, ix, arm):
    top = rows[arm+"__top"][ix]
    return dict(kl=float(rows[arm+"__kl"][ix].mean(dtype=np.float64)),
                nll=float(rows[arm+"__nll"][ix].mean(dtype=np.float64)),
                matches=int((top==rows["teacher"][ix]).sum()),text=int((top==rows["target"][ix]).sum()))


def charges(rows, ix, prices):
    hist = 2*4*5280*2
    transient = 6*5280*2
    avg_history = float(hist*(rows["position"][ix]+1).mean())
    candidate = prices["q4_5"]+transient+avg_history
    return dict(history_per_token=hist,extra_state_traffic=transient,mean_extra_history=avg_history,
                rank_one=candidate,secant=prices["q4_5"]+transient,
                separate_scan=candidate+(prices["q4_5"]-prices["q4_4"]),
                eight_to_rank_one=prices["q4_8"]/candidate,free_four_to_eight=prices["q4_8"]/prices["q4_5"],
                free_last_refresh=prices["q4_8"]/prices["q4_6"])


def existing_controls(reports, d, n):
    ctrl = prior_controls(reports,d)
    for a,v in reports[198]["domains"][d]["stats"].items():
        ctrl["198_"+a] = (reports[198]["costs"][a],v["kl"],v["nll"],v["matches"])
    old = reports[200]
    for a,v in old["domains"][d]["matched"].items():
        c = old["ledger"]["base"] if a=="base" else old["ledger"]["selected_cost"][a]
        ctrl["200_"+a] = (c,v["kl"],v["nll"],v["matches"])
    extra_hits = [(v["price"],1-v["actual_hits"]/n) for v in reports[191]["domains"][d]["sources"].values()]
    return ctrl,extra_hits


def reference_frontier(reports, d, measured, ledger, n):
    ctrl, extra_hits = existing_controls(reports,d,n)
    prices = reports[183]["prices"]
    for a,c in (("native7",prices["q4_7"]),("joint5",prices["q4_5"]),("secant8",ledger["secant"]),("sign8",ledger["rank_one"])):
        v = measured[a]
        ctrl["201_"+a] = (c,v["kl"],v["nll"],v["matches"])
    return ctrl,extra_hits


def endpoint_budget(reports, d, n, paid):
    # Use only evidence that was already available before collecting E201.
    controls, extra = existing_controls(reports,d,n)
    kl = distinct_prices([(v[0],v[1]) for v in controls.values()])
    hits = distinct_prices([(v[0],1-v[3]/n) for v in controls.values()]+extra)
    def cost_at(points,loss):
        c,y = np.array(points).T
        break_even = min_cost(loss,points)
        checked = linprog(c/1e9,A_ub=[y],b_ub=[loss],A_eq=[np.ones(len(c))],b_eq=[1.],
                          bounds=(0.,None),method="highs")
        if not checked.success or abs(checked.fun*1e9-break_even)>5:
            raise ValueError("Endpoint quality price differs from the independent mixture LP")
        return break_even
    out = {}
    for a in ("M_phase_8","M4U_8","U_unit_8"):
        native = reports[193]["domains"][d]["stats"][a]
        c_kl, c_hit = cost_at(kl,native["kl"]),cost_at(hits,1-native["matches"]/n)
        limit = min(c_kl,c_hit)/1.15
        nll_limit = price_at(limit,controls)["nll"]
        out[a] = dict(kl=native["kl"],matches=native["matches"],nll=native["nll"],
                      equivalent_kl_bytes=c_kl,equivalent_hit_bytes=c_hit,maximum_candidate_bytes=limit,
                      best_kl_reference_nll_at_limit=nll_limit,nll_at_limit_passes=native["nll"]<=nll_limit,
                      headroom_after_ordinary_five=limit-reports[183]["prices"]["q4_5"],
                      price_if_reproduced=price_arm(native,paid,controls,extra,n))
    return out


def price(v,cost,controls,extra,n):
    result = price_arm(v,cost,controls,extra,n)
    kl = distinct_prices([(a[0],a[1]) for a in controls.values()])
    hits = distinct_prices([(a[0],1-a[3]/n) for a in controls.values()]+extra)
    result["minimum_matches"] = ceil(n*(1-affordable_kl(1.15*cost,hits))-1e-10)
    result["maximum_kl"] = affordable_kl(1.15*cost,kl)
    passed = (v["matches"]>=result["minimum_matches"] and v["kl"]<=result["maximum_kl"]
              and v["nll"]<=result["same_cost_best_kl"]["nll"])
    if passed!=result["passes"]:
        raise ValueError("Cost and threshold disagree")
    return result


def rank_recovery(panel, mask, rows, ix, arms):
    y, base = rows["teacher"][ix], rows["native4__top"][ix]
    stable = y==panel["ind_teacher"][mask]
    wrong = stable & (base!=y)
    rank = panel["rank_if_top8"][mask]
    deep_hit = rows["native8__top"][ix]==y
    bands = {"second":rank==2,"third_to_eighth":rank>=3,"outside_eight":rank==0}
    subsets = {}
    for b,band in bands.items():
        sub = wrong & band
        subsets[b] = dict(wrong=int(sub.sum()),repaired_by_eight=int((sub&deep_hit).sum()),
                         repairs={a:int((sub & (rows[a+"__top"][ix]==y)).sum()) for a in arms},
                         shared_with_eight={a:int((sub & deep_hit & (rows[a+"__top"][ix]==y)).sum()) for a in arms})
    deep_only = wrong & (rank!=2) & deep_hit
    per_arm = {}
    five = rows["native5__top"][ix]==y
    for a in arms:
        hit = rows[a+"__top"][ix]==y
        per_arm[a] = dict(repaired=int((wrong & hit).sum()),harmed=int((stable & (base==y) & ~hit).sum()),
                          recovers_hard_eight=int((deep_only&hit).sum()),
                          hard_new_since_five=int((deep_only&hit&~five).sum()),
                          hard_lost_since_five=int((deep_only&~hit&five).sum()))
    return subsets,per_arm,ix[deep_only]


def diagnostic(rows, ix):
    result = {}
    for name in DIAGNOSTICS:
        values = rows[name][ix].astype(np.float64)
        result[name] = dict(median=float(np.median(values)),mean=float(values.mean()),
                            q25_q75=np.quantile(values,[.25,.75]).tolist())
    return result


def switch_halves(earlier, take, panel, group):
    """Isolate the two weight-bank substitutions at fixed input gains and depth."""
    out, arrays = {}, {}
    y, base = panel["teacher_top"][group], panel["base"][group]
    stable = y==panel["ind_teacher"][group]
    docs = panel["document"][group]
    for arm, name in (("MM","M_phase_8"),("MU","M4U_8"),("UM","U4M_8"),("UU","U_phase_8")):
        correct = earlier[name+"__top"][take]==y
        loss = earlier[name+"__kl"][take].astype(float)
        arrays[arm] = (correct.astype(float),loss)
        out[arm] = dict(matches=int(correct.sum()),kl=float(loss.mean()),
                        stable_repaired=int((stable & (base!=y) & correct).sum()),
                        stable_harmed=int((stable & (base==y) & ~correct).sum()))
    effects = {}
    for field,idx in (("hit_fraction",0),("kl",1)):
        mm,mu,um,uu = (arrays[a][idx] for a in ("MM","MU","UM","UU"))
        early = ((um-mm)+(uu-mu))/2
        late = ((mu-mm)+(uu-um))/2
        np.testing.assert_allclose(early+late,uu-mm,atol=1e-10)
        effects[field] = {name:dict(mean=float(val.mean()),doc_ci95=paired_net(val,docs))
                          for name,val in (("switch_early_to_U",early),("switch_late_to_U",late),
                                           ("interaction",uu-um-mu+mm))}
    return dict(methods=out,effects=effects)


def main(args):
    folder = args.evidence/"201"
    log_file, pos_file = folder/"capture.jsonl",folder/"positions.npz"
    journal = read(log_file)
    doc = [r for r in journal if r["kind"]=="document"]
    if (journal[-1].get("rows_sha")!=digest(pos_file) or len(doc)!=24 or sum(r["positions"] for r in doc)!=3584
            or sum(r["reference_positions"] for r in doc)!=896):
        raise ValueError("Incomplete data")
    for name,want in journal[0]["hashes"].items():
        p = Path("scripts")/Path(name).name if Path(name).is_absolute() else Path(name)
        if digest(p)!=want:
            raise ValueError(f"Changed capture input {p}")
    report_ids = (183,185,186,188,189,190,191,192,193,195,196,198,200)
    inputs = [args.evidence/str(k)/"summary.json" for k in report_ids]
    reports = {k:json.loads(p.read_text()) for k,p in zip(report_ids,inputs,strict=True)}
    panel_file = args.evidence/"192"/"positions.npz"
    if digest(panel_file)!=reports[192]["hashes"][str(panel_file)]:
        raise ValueError("Candidate identities changed")
    panel = dict(np.load(panel_file,allow_pickle=False))
    rows = dict(np.load(pos_file,allow_pickle=False))
    aligned = align(rows,keys(panel))
    earlier_rows = args.evidence/"193"/"positions.npz"
    if digest(earlier_rows)!=reports[193]["hashes"][str(earlier_rows)]:
        raise ValueError("Changed exact weight-switch outcomes")
    earlier = dict(np.load(earlier_rows,allow_pickle=False))
    order = align(earlier,keys(panel))
    np.testing.assert_array_equal(earlier["teacher"][order],panel["teacher_top"])
    for a,b in (("teacher","teacher_top"),("native4__top","base"),("target","target")):
        np.testing.assert_array_equal(rows[a][aligned],panel[b])
    arms = [k[:-5] for k in rows if k.endswith("__top")]
    prices = reports[183]["prices"]
    by_domain = {}
    total_hard = 0
    for d in DOMAINS:
        group = panel["domain"]==d
        ix, full = aligned[group],np.flatnonzero(rows["domain"]==d)
        measured = {a:stats(rows,ix,a) for a in arms}
        whole = {a:stats(rows,full,a) for a in arms}
        ledger = charges(rows,ix,prices)
        controls, extra = reference_frontier(reports,d,measured,ledger,len(ix))
        cost = dict(lane8=ledger["rank_one"],frozen6=prices["q4_5"],frozen7=prices["q4_5"],
                    frozen8=prices["q4_5"],last_refresh8=prices["q4_6"],recenter_old8=prices["q4_6"],
                    recenter_fresh8=prices["q4_6"])
        priced = {a:price(measured[a],cost[a],controls,extra,len(ix)) for a in COMPARED}
        bands,stable,hard = rank_recovery(panel,group,rows,ix,arms)
        total_hard+=len(hard)
        evidence = reports[200]["domains"][d]["stable_rank_repairs"]
        for band,b in bands.items():
            if (b["wrong"],b["repaired_by_eight"])!=(evidence[band]["misses"],evidence[band]["same_core_eight"]):
                raise ValueError("The prespecified hard corrections changed")
        pairing = {}
        for a,b in (("lane8","sign8"),("lane8","secant8"),("lane8","joint5"),("frozen8","lane8"),
                    ("recenter_fresh8","recenter_old8"),("last_refresh8","frozen8"),("true_input8","native8")):
            delta = rows[a+"__kl"][full].astype(np.float64)-rows[b+"__kl"][full]
            pairing[a+" minus "+b] = dict(mean_kl=float(delta.mean()),doc_ci95=paired_net(delta,rows["document"][full]))
        by_domain[d] = dict(matched_positions=len(ix),full_positions=len(full),matched=measured,whole=whole,ledger=ledger,
                            prices=priced,control_count=len(controls),rank_bands=bands,stable=stable,hard_positions=len(hard),
                            geometry_whole=diagnostic(rows,full),geometry_hard=diagnostic(rows,hard),paired=pairing,
                            exact_endpoint_budget=endpoint_budget(reports,d,len(ix),ledger["rank_one"]),
                            weight_switch=switch_halves(earlier,order[group],panel,group))
    if total_hard!=57:
        raise ValueError(f"Unexpected total of farther-rank true repairs: {total_hard}")
    independent = [r["checks"]["independent"] for r in doc if "independent" in r["checks"]]
    if len(independent)!=2:
        raise ValueError("Missing independent Jacobian checks")
    checks = {f:max(r["checks"][f] for r in doc) for f in ("defect_identity","joint_primal_vs_native","joint_jv_vs_smooth")}
    checks.update(independent=independent,
                  reference_error=max(r["reference_error"] for r in doc),
                  closed_relative=max(v for r in doc for v in r["checks"]["closed_vs_loop"].values()))
    files = [*inputs,log_file,pos_file,panel_file,earlier_rows,args.protocol,Path("scripts")/Path(__file__).name]
    print(json.dumps(dict(domains=by_domain,hard_positions=total_hard,
                          passes_both={a:all(d["prices"][a]["passes"] for d in by_domain.values()) for a in COMPARED},
                          checks=checks,resources=journal[-1],hashes={str(f):digest(f) for f in files}),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("protocol",type=Path)
    main(parser.parse_args())
