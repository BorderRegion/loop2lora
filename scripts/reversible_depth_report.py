"""Price the two-anchor fold on matched prefixes and identify the deep decisions it recovers."""

import argparse
import json
from pathlib import Path

import numpy as np

from anchor_jacobian_report import price, reference_frontier, stats
from logit_direction import digest, read
from stable_depth_decisions import DOMAINS, align, keys, paired_net


def pricing(prices):
    width,groups,half = 5280,55,48
    flow = 4*groups*(96*half+half*half+2*half)
    op = groups*96*96
    indices = 2*4*2*width*8
    transient = 4*width*2
    fee = 4*flow+2*op+transient+indices+4
    cost = {f"native{t}":prices[f"q4_{t}"] for t in range(4,9)}
    for k in range(6,9):
        cost[f"ridge{k}"] = cost["native5"]+2*op+transient+4
        for kind in ("fold","direct"):
            cost[kind+str(k)] = cost["native5"]+fee
    for kind in ("fold","direct"):
        cost[kind+"_reanchor8"] = cost["native6"]+fee
    cost["constant8"] = cost["native5"]+transient
    return cost,dict(shear_parameters=flow,active_matrix_parameters=op,two_flow_reads=4*flow,
                     operator_read=2*op,scalar=4,temporary_vectors=transient,index_reads=indices,
                     fold_fee=fee,stock_eight_to_five_plus_fold=cost["native8"]/cost["fold8"],
                     skipped_core_layers=3*4,kv_bytes_per_element=2,kv_bytes_saved_per_history_token=3*4*2*width*2)


def transfer(rows, ix, independent, arms):
    y = rows["teacher"][ix]
    stable = y==independent
    base = y==rows["native5__top"][ix]
    eight = y==rows["native8__top"][ix]
    repairable = stable & ~base & eight
    kept = {}
    for name in arms:
        ok = rows[name+"__top"][ix]==y
        kept[name] = dict(stable_repairs=int((stable & ~base & ok).sum()),
                          stable_harms=int((stable & base & ~ok).sum()),
                          recovers_true_eight_repairs=int((repairable & ok).sum()))
    return dict(stable=int(stable.sum()),stable_five_errors=int((stable&~base).sum()),
                eight_repairs=int(repairable.sum()),outcomes=kept)


def summaries(rows, ix, arms):
    s = {}
    for arm in arms:
        s[arm] = stats(rows,ix,arm)
        s[arm]["target_kl"] = float(rows[arm+"__target_kl"][ix].mean(dtype=np.float64))
        s[arm]["state_mse"] = float(rows[arm+"__state_mse"][ix].mean(dtype=np.float64))
    return s


def posthoc_menu(rows,ix,menu):
    y = rows["teacher"][ix]
    top = np.stack([rows[a+"__top"][ix] for a in menu])
    losses = np.stack([rows[a+"__kl"][ix] for a in menu])
    return dict(arms=menu,maximum_matches=int((top==y).any(0).sum()),
                minimum_kl=float(losses.min(0).mean(dtype=np.float64)))


def main(args):
    root = args.evidence/"202"
    capfile,fitfile,evalfile,rowsfile = [root/f for f in ("capture.jsonl","fit.jsonl","eval.jsonl","positions.npz")]
    cap,fit,ev = [read(f) for f in (capfile,fitfile,evalfile)]
    model_file = Path("scripts/reversible_depth.py")
    if (ev[-1]["rows_sha"]!=digest(rowsfile) or fit[0]["hashes"][str(capfile)]!=digest(capfile)
            or ev[0]["hashes"][str(fitfile)]!=digest(fitfile) or cap[-1]["positions"]!=12032
            or ev[-1]["positions"]!=4352 or any(j[0]["hashes"][str(args.protocol)]!=digest(args.protocol) for j in (cap,fit,ev))
            or any(next(v for k,v in j[0]["hashes"].items() if k.endswith("/reversible_depth.py"))!=digest(model_file) for j in (fit,ev))):
        raise ValueError("Changed inputs or execution")
    selected = {r["arm"]:r for r in fit if r["kind"]=="selected"}
    ckpt = {a:(root/"weights"/(a+".pt")) for a in ("ridge","fold","direct")}
    for a,p in ckpt.items():
        if digest(p)!=(fit[0]["ridge_sha"] if a=="ridge" else selected[a]["sha"]):
            raise ValueError("Unverified checkpoint")
    sources = [args.evidence/str(i)/"summary.json" for i in (183,185,186,188,189,190,191,192,193,195,196,198,200,201)]
    prior = {int(p.parent.name):json.loads(p.read_text()) for p in sources}
    panel_file = args.evidence/"192"/"positions.npz"
    if digest(panel_file)!=prior[192]["hashes"][str(panel_file)]:
        raise ValueError("Different stable decision panel")
    panel, rows = [dict(np.load(p,allow_pickle=False)) for p in (panel_file,rowsfile)]
    order = align(rows,keys(panel))
    np.testing.assert_array_equal(rows["teacher"][order],panel["teacher_top"])
    np.testing.assert_array_equal(rows["target"][order],panel["target"])
    direction_file, bound_file = root/"direction.npz", root/"direction.json"
    bound = json.loads(bound_file.read_text())
    bound_script = Path("scripts/reversible_direction_bound.py")
    if (digest(direction_file)!=bound["rows_sha"] or bound["capture_sha"]!=digest(capfile)
            or bound["source_sha"]!=digest(bound_script)):
        raise ValueError("Changed post-hoc projection inputs")
    direction = dict(np.load(direction_file,allow_pickle=False))
    held_tokens = np.flatnonzero(np.isin(rows["domain"],DOMAINS))
    if len(held_tokens)!=bound["positions"] or len(direction["domain"])!=len(held_tokens):
        raise ValueError("Incomplete projection evidence")
    direction_order = align(direction,list(zip(rows["domain"][held_tokens],rows["document"][held_tokens],
                                               rows["position"][held_tokens],strict=True)))
    for t in (6,7,8):
        np.testing.assert_allclose(direction[f"energy{t}"][direction_order]/5280.,rows[f"anchor_mse{t}"][held_tokens],
                                   rtol=2e-6,atol=1e-8)
    arms = [k[:-5] for k in rows if k.endswith("__top")]
    if selected["fold"]["epoch"]==0:
        for t in (6,7,8):
            for m in ("top","kl","target_kl","nll","state_mse"):
                np.testing.assert_array_equal(rows[f"fold{t}__{m}"],rows[f"ridge{t}__{m}"])
    cost,ledger = pricing(prior[183]["prices"])
    domains = {}
    for d in DOMAINS:
        group = panel["domain"]==d
        ix,full = order[group],np.flatnonzero(rows["domain"]==d)
        n = len(ix)
        measured,all_pos = [summaries(rows,i,arms) for i in (ix,full)]
        old = prior[201]["domains"][d]
        ctrl,hits = reference_frontier(prior,d,old["matched"],old["ledger"],n)
        preflight = {str(t):price(measured["native8"],cost["native"+str(t)]+ledger["fold_fee"],ctrl,hits,n)
                     for t in (5,6)}
        nofee = price(measured["native8"],cost["native5"],ctrl,hits,n)
        historical = {a:price(measured[a],cost[a],ctrl,hits,n) for a in ("fold8","direct8","fold_reanchor8","direct_reanchor8")}
        def with_controls(choices):
            extra = dict(ctrl)
            for a in choices:
                v = measured[a]
                extra["202_"+a] = (cost[a],v["kl"],v["nll"],v["matches"])
            return extra
        basic = [a for a in cost if a.startswith(("native","ridge","constant"))]
        against_ridge = {a:price(measured[a],cost[a],with_controls(basic),hits,n) for a in historical}
        matched = {}
        for a in historical:
            opposite = "direct" if a.startswith("fold") else "fold"
            options = basic+[k for k in cost if k.startswith(opposite)]
            matched[a] = price(measured[a],cost[a],with_controls(options),hits,n)
        pairs = {}
        for a,b in (("fold8","native5"),("direct8","fold8"),("fold_shift8","fold8"),("fold_reanchor8","native6"),
                    ("fold_reanchor8","fold8"),("direct_reanchor8","fold_reanchor8")):
            x = rows[a+"__kl"][full].astype(float)-rows[b+"__kl"][full]
            change = (rows[a+"__top"][full]==rows["teacher"][full]).astype(float)-(rows[b+"__top"][full]==rows["teacher"][full])
            pairs[a+" minus "+b] = dict(kl=float(x.mean()),kl_doc_ci95=paired_net(x,rows["document"][full]),
                                         hit_fraction=float(change.mean()),hit_doc_ci95=paired_net(change,rows["document"][full]))
        horizons = {}
        for t in (6,7,8):
            init_kl = rows[f"anchor_kl{t}"][full].mean(dtype=np.float64)
            motion = rows[f"anchor_mse{t}"][full].mean(dtype=np.float64)
            horizons[t] = {a:dict(target_kl=all_pos[a+str(t)]["target_kl"],
                                  state_error_over_no_motion=all_pos[a+str(t)]["state_mse"]/motion,
                                  fraction_of_kl_closed=1-all_pos[a+str(t)]["target_kl"]/init_kl) for a in ("ridge","fold","direct")}
            for a in ("ridge","fold"):
                lerr = rows[f"{a}_latent_error{t}"][full].mean(dtype=np.float64)
                lenergy = rows[f"{a}_latent_motion{t}"][full].mean(dtype=np.float64)
                horizons[t][a]["latent_error_over_no_motion"] = lerr/lenergy
            horizons[t]["no_motion_target_kl"] = init_kl
        menu = basic.copy()
        menu = [a for a in menu if a not in ("native6","native7","native8")]
        menu += [f"{a}{t}" for a in ("fold","direct") for t in (6,7,8)]+["fold_shift8"]
        oracle = posthoc_menu(rows,ix,menu)
        oracle["minimum_matches_even_at_zero_fee"] = nofee["minimum_matches"]
        oracle["maximum_kl_even_at_zero_fee"] = nofee["maximum_kl"]
        dmask = direction["domain"]==d
        projection = {}
        for t in (6,7,8):
            energy = direction[f"energy{t}"][dmask].sum()
            projection[t] = {name:float(direction[f"{name}{t}"][dmask].sum()/energy) for name in ("one","group")}
            for name,ratio in projection[t].items():
                np.testing.assert_allclose(ratio,bound["domains"][d][str(t)][name],atol=1e-12)
        domains[d] = dict(positions=n,full_positions=len(full),matched=measured,whole=all_pos,training_free_target_price=preflight,
                          prices_historical=historical,prices_with_raw_models=against_ridge,prices_with_matched_endpoint=matched,
                          stable_five=transfer(rows,ix,panel["ind_teacher"][group],arms),paired=pairs,horizon_full=horizons,
                          posthoc_fixed_output_menu=oracle,oracle_displacement_energy_fraction=projection)
    held = rows["domain"]=="validation"
    for name,r in selected.items():
        np.testing.assert_allclose(rows[name+"8__target_kl"][held].mean(dtype=np.float64),r["validation"]["target_kl"],atol=1e-7,rtol=0)
        if int((rows[name+"8__top"][held]==rows["teacher"][held]).sum())!=r["validation"]["external_matches"]:
            raise ValueError("Validation selection changed on independent replay")
    files = [*sources,panel_file,args.protocol,capfile,fitfile,evalfile,rowsfile,*ckpt.values(),model_file,
             direction_file,bound_file,bound_script,
             *[Path("scripts")/n for n in ("reversible_capture_receipt.py","reversible_depth_capture.py","reversible_depth_fit.py",
                                          "reversible_depth_eval.py",Path(__file__).name)]]
    out = dict(domains=domains,costs=cost,ledger=ledger,selected={k:v["epoch"] for k,v in selected.items()},
               gates={a:all(v["prices_with_matched_endpoint"][a]["passes"] for v in domains.values()) for a in matched},
               checks={r["domain"]:r["checks"] for r in ev if r.get("checks")},
               maximum_reference_error=max(r["reference_error"] for r in ev if r["kind"]=="document"),
               resources=dict(capture=cap[-1],fit=fit[-1],evaluation=ev[-1]),hashes={str(p):digest(p) for p in files})
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("protocol",type=Path)
    main(p.parse_args())
