"""Recheck branch KL, feasible decisions, and quality-matched prices on the two corpora."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from anchor_jacobian_report import price, stats
from branch_odds import clipped, drift, intervals
from branch_odds_price import SOURCES, competitors, preflight
from logit_direction import digest, read
from residual_transport_report import paired
from stable_depth_decisions import DOMAINS, align, keys


def verify_replays(r,fit):
    err = 0.
    for d in DOMAINS:
        ix = r["domain"]==d
        for s in SOURCES:
            for method in ("move","mass"):
                a = s+"_"+method
                b,m,u,w,c = [r[a+"__"+k][ix] for k in ("b","s","u","mass","bin")]
                delta = drift(b,m)
                opts = {}
                for kind,groups in (("bins",c),("common",np.zeros_like(c))):
                    coefs = np.array(fit[d][a][kind]["alpha"])
                    opts[kind] = b+coefs[groups]*delta
                opts["bound"] = clipped(b,delta,u)
                opts["free"] = u
                for kind,z in opts.items():
                    diff = w*(expit(u)*(np.logaddexp(0.,-z)-np.logaddexp(0.,-m))+
                              expit(-u)*(np.logaddexp(0.,z)-np.logaddexp(0.,m)))
                    check = r[s+"__kl"][ix]+diff.sum(axis=1)
                    err = max(err,float(np.abs(check-r[a+"_"+kind+"__kl"][ix]).max()))
    if err>2e-10:
        raise ValueError("Per-node observations do not reproduce the deployed or bounded KL")
    return err


def paired_choices(r,ix,stable,s):
    first,second = r["top2"][ix].T
    y = r["teacher"][ix]
    b,m = r["odds4"][ix],r[s+"__pair_odds"][ix]
    delta = drift(b,m)
    switch = (m<0.)|((m==0.)&(second<first))
    lo = np.minimum(b,b+3*delta)
    feasible = (lo<0.)|((lo==0.)&(second<first))
    cohorts = {}
    for name,mask in (("second_is_target",stable&(y==second)),("first_is_target",stable&(y==first))):
        cohorts[name] = dict(n=int(mask.sum()),moved_toward_second=int((mask&(delta<0)).sum()),
                             source_prefers_second=int((mask&switch).sum()),
                             can_prefer_second_in_interval=int((mask&feasible).sum()))
    return cohorts


def identical_pair_readings(r,independent):
    first,second = r["top2"].T
    teacher = r["teacher"]
    eligible = (teacher==independent)&((first==teacher)|(second==teacher))
    answer = {}
    for s in SOURCES:
        groups = defaultdict(list)
        identified = defaultdict(list)
        for i in np.flatnonzero(eligible):
            key = float(r["odds4"][i]),float(r[s+"__pair_odds"][i])
            groups[key].append(i)
            identified[key+(int(first[i]),int(second[i]))].append(i)
        def tally(cells):
            conflicts,loss,rows_in_conflict = [],0,0
            for key,indices in cells.items():
                keep = [i for i in indices if first[i]==teacher[i]]
                switch = [i for i in indices if second[i]==teacher[i]]
                if keep and switch:
                    conflicts.append((key,keep[0],switch[0]))
                    loss += min(len(keep),len(switch))
                    rows_in_conflict += len(indices)
            witness = None
            if conflicts:
                key,i,j = min(conflicts)
                witness = dict(reading=list(key),indices=[int(i),int(j)])
            return dict(n=int(eligible.sum()),cells=len(cells),mixed_cells=len(conflicts),mixed_rows=rows_in_conflict,
                        minimum_errors=loss,witness=witness)
        answer[s] = dict(odds_only=tally(groups),with_word_ids=tally(identified))
    return answer


def check_greedy_coordinates(r,g):
    worst = 0.
    rank = r["teacher_rank4"][:,None]-1
    for s in SOURCES:
        for method in ("move","mass","mirror"):
            a = s+"_"+("move" if method=="mirror" else method)
            nodes = r[a+"__nodes"].astype(np.int64)-1
            b,m = r[a+"__b"],r[a+"__s"]
            d = drift(b,m)
            first,last = (m+d,m-2*d) if method=="mirror" else (b,b+3*d)
            lo,hi = np.minimum(first,last),np.maximum(first,last)
            at = g[s+"_"+method+"__odds"]
            start,mid,end = intervals(nodes,65536)
            on_path = (rank>=start)&(rank<end)
            chosen = np.where(rank<mid,hi,lo)
            worst = max(worst,float(np.max(np.maximum(lo-at,at-hi))),float(np.abs(at[on_path]-chosen[on_path]).max()))
    if worst>2e-10:
        raise ValueError("Stored greedy witness left its interval or failed to favor the target on its path")
    return worst


def main(root):
    f = root/"205"
    file = f/"positions.npz"
    log = read(f/"run.jsonl")
    decision = json.loads((f/"greedy.json").read_text())
    fees = json.loads((f/"preflight.json").read_text())
    if (digest(file)!=log[-1]["rows_sha"] or log[-1]["positions"]!=896 or preflight(root)!=fees
            or digest(f/"greedy.npz")!=decision["sha"]):
        raise ValueError("Different source, price registration or result")
    for k,v in log[0]["hashes"].items():
        path = Path(k)
        if path.is_absolute():
            path = Path("scripts")/path.name
        if digest(path)!=v:
            raise ValueError(f"Changed evidence or executed source: {k}")
    for name,folder in (("branch_odds.py",Path("scripts")),("branch_odds_decision.py",Path("scripts")),
                        ("decision.md",Path("experiments/205-branch-odds")),("positions.npz",f),("preflight.json",f)):
        if digest(folder/name)!=decision["hashes"][name]:
            raise ValueError(f"Changed decision experiment input: {name}")
    r,g,old,p,stock = [dict(np.load(path,allow_pickle=False)) for path in
                        (file,f/"greedy.npz",root/"203"/"positions.npz",root/"192"/"positions.npz",root/"183"/"metrics.npz")]
    order = align(g,keys(r))
    g = {k:v[order] for k,v in g.items()}
    coordinate_error = check_greedy_coordinates(r,g)
    oi,pi,si = [align(a,keys(r)) for a in (old,p,stock)]
    for k in ("teacher","target"):
        np.testing.assert_array_equal(r[k],old[k][oi])
    for a in ("q4_4","q4_6","q4_8","anchor_6"):
        np.testing.assert_array_equal(r[a+"__top"],stock[a+"__top"][si])
        for k in ("kl","nll"):
            np.testing.assert_allclose(r[a+"__"+k],stock[a+"__"+k][si],atol=3e-5,rtol=0.)
    fit = next(v["coefficients"] for v in log if v["kind"]=="calibration")
    err = verify_replays(r,fit)
    arms = [k[:-5] for k in r if k.endswith("__top")]
    deploy = [s+"_"+method+"_"+kind for s in SOURCES for method in ("move","mass") for kind in ("bins","common")]
    _,frontier = competitors(root)
    summary = {}
    for d in DOMAINS:
        ix = np.flatnonzero(r["domain"]==d)
        y = r["teacher"][ix]
        stable = p["ind_teacher"][pi[ix]]==y
        base = r["q4_4__top"][ix]==y
        deep = stable&~base&(r["q4_8__top"][ix]==y)
        deep5 = stable&(old["native5__top"][oi[ix]]!=y)&(r["q4_8__top"][ix]==y)
        six5 = deep5&(r["q4_6__top"][ix]==y)
        all_stats = {a:stats(r,ix,a) for a in arms}
        fixes = {}
        for a in arms:
            hit = r[a+"__top"][ix]==y
            fixes[a] = dict(stable_repaired=int((stable&~base&hit).sum()),stable_harmed=int((stable&base&~hit).sum()),
                            common_four_to_eight=int((deep&hit).sum()),of_five_to_eight=int((deep5&hit).sum()),
                            of_five_to_six_retained=int((six5&hit).sum()))
        ref,extra = frontier[d]
        prices,geometry,greedy = {},{},{}
        for s in SOURCES:
            source = fees[d][s]
            for a in [k for k in deploy if k.startswith(s+"_")]:
                others = dict(ref)
                for b in deploy:
                    if b!=a:
                        b_source = next(k for k in SOURCES if b.startswith(k+"_"))
                        v = all_stats[b]
                        others[b] = fees[d][b_source]["paid"],v["kl"],v["nll"],v["matches"]
                prices[a] = price(all_stats[a],source["paid"],others,extra,len(ix))
            privileged = {}
            for tag in ("move_bound","mass_bound","move_free","mass_free","best_bound","best_ray","best_free"):
                v = all_stats[s+"_"+tag]
                # Only KL of the appropriate oracle is globally optimal within its action family.
                privileged[tag] = {k:price(v,cost,ref,extra,len(ix)) for k,cost in
                                   (("paid",source["paid"]),("free_postprocessing",source["source"]))}
            geometry[s] = dict(pair=paired_choices(r,ix,stable,s),ideal=privileged,
                               all_bounded=float(r[s+"__all_bounded_floor"][ix].mean()),
                               all_ray=float(r[s+"__all_ray_floor"][ix].mean()),
                               even_free_ambiguous=float(r[s+"__even_free_ambiguous_floor"][ix].mean()),
                               mean_motion_best_overlap=float(r[s+"__motion_best_overlap"][ix].mean()),
                               mean_motion_mass_overlap=float(r[s+"__motion_mass_overlap"][ix].mean()))
            for a in ("move","mass","mirror"):
                name = s+"_"+a
                subset = {}
                for measure in ("strict_or_original","witness","permissive"):
                    ok = g[name+"__"+measure][ix]
                    subset[measure] = dict(hits=int(ok.sum()),of_deep=int((ok&deep).sum()),of_deep_five=int((ok&deep5).sum()),
                                           of_six=int((ok&six5).sum()))
                low = g[name+"__strict_or_original"][ix]
                mid = g[name+"__witness"][ix]
                hi = g[name+"__permissive"][ix]
                if np.any(low&~mid) or np.any(mid&~hi):
                    raise ValueError("Greedy witness escaped numerical brackets")
                greedy[name] = subset
        pairwise = {a+" minus "+b:paired(r,ix,a,b) for s in SOURCES for a,b in
                    ((s+"_move_bins",s),(s+"_move_bins",s+"_mass_bins"),(s+"_move_bins",s+"_move_common"))}
        summary[d] = dict(positions=len(ix),true_four_to_eight=int(deep.sum()),true_five_to_eight=int(deep5.sum()),
                          true_five_to_six_retained=int(six5.sum()),metrics=all_stats,corrections=fixes,prices=prices,
                          geometry=geometry,greedy=greedy,paired_documents=pairwise,minimum_nodes=decision["domains"][d])
    if sum(v["true_five_to_eight"] for v in summary.values())!=181 or sum(v["true_five_to_six_retained"] for v in summary.values())!=82:
        raise ValueError("Stable correction cohorts changed")
    files = [file,f/"preflight.json",f/"run.jsonl",f/"greedy.json",f/"greedy.npz",root/"183"/"capture.jsonl",
             root/"183"/"metrics.npz",root/"192"/"positions.npz",root/"203"/"positions.npz",root/"204"/"summary.json",
             *sorted(Path("scripts").glob("branch_odds*.py")),*[Path("experiments/205-branch-odds")/k for k in ("protocol.md","decision.md")]]
    return dict(domains=summary,gates={a:all(v["prices"][a]["passes"] for v in summary.values()) for a in deploy},
                pair_reading_collisions=identical_pair_readings(r,p["ind_teacher"][pi]),
                max_independent_conditional_error=err,max_greedy_coordinate_error=coordinate_error,
                seconds=[log[-1]["seconds"],decision["seconds"]],
                peak_bytes=max(log[-1]["peak_rss"],decision["peak_rss"]),hashes={str(p):digest(p) for p in files})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    print(json.dumps(main(cli.parse_args().root),indent=2,allow_nan=False))
