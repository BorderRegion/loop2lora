"""Compare causal value writers on fixed prefixes, including both matched-cost controls."""

import argparse
import gzip
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np

from block_product_report import prior_controls
from coarse_step_report import price_arm
from logit_direction import digest, read
from predictive_depth_budget import distinct_prices
from source_additivity import affordable_kl
from stable_depth_decisions import DOMAINS, align, corrections, keys, paired_net


ARMS = ("edge_delta", "aligned_delta", "edge_value")
EARLIER = (183, 185, 186, 188, 189, 190, 191, 192, 193, 195, 196, 198)


def metrics(rows, take, arm):
    teacher = rows["teacher"][take]
    predicted = rows[arm+"__top"][take]
    return dict(n=len(teacher), kl=float(rows[arm+"__kl"][take].mean(dtype=np.float64)),
                nll=float(rows[arm+"__nll"][take].mean(dtype=np.float64)),
                matches=int((predicted==teacher).sum()), text=int((predicted==rows["target"][take]).sum()))


def comparisons(rows, take):
    out = {}
    teacher = rows["teacher"][take]
    ours = rows["edge_delta__top"][take]==teacher
    for other in ("base","aligned_delta","edge_value"):
        their = rows[other+"__top"][take]==teacher
        kl_diff = rows["edge_delta__kl"][take].astype(np.float64)-rows[other+"__kl"][take]
        docs = rows["document"][take]
        out[other] = dict(repaired=int((ours&~their).sum()), harmed=int((their&~ours).sum()),
                          mean_kl_difference=float(kl_diff.mean()), kl_difference_ci95=paired_net(kl_diff,docs),
                          hit_difference_ci95=paired_net(ours.astype(int)-their,docs))
    return out


def oracle_envelope(rows, take, arms):
    best = np.min([rows[a+"__kl"][take] for a in arms],axis=0)
    hits = np.any([rows[a+"__top"][take]==rows["teacher"][take] for a in arms],axis=0)
    return dict(kl_floor=float(best.mean(dtype=np.float64)),matches_ceiling=int(hits.sum()))


def stable_ranks(panel, group, rows, take, same_core_eight):
    teacher = panel["teacher_top"][group]
    miss = (teacher==panel["ind_teacher"][group]) & (teacher!=panel["base"][group])
    rank = panel["rank_if_top8"][group]
    transfer = rows["edge_delta__top"][take]==teacher
    any_writer = np.any([rows[a+"__top"][take]==teacher for a in ARMS],axis=0)
    eight = panel["q4_8"][group]==teacher
    continued = same_core_eight[group]==teacher
    out = {}
    for name, band in (("second",rank==2),("third_to_eighth",rank>=3),("outside_eight",rank==0)):
        eligible = miss & band
        out[name] = dict(misses=int(eligible.sum()),main=int((eligible&transfer).sum()),
                         any_writer=int((eligible&any_writer).sum()),plain_eight=int((eligible&eight).sum()),
                         same_core_eight=int((eligible&continued).sum()))
    if sum(v["misses"] for v in out.values())!=int(miss.sum()):
        raise ValueError("Candidate ranks do not partition stable misses")
    return out


def costs(reports, selected):
    heads, dim, layers, transfers = 55, 96, 4, 3
    proposal = (heads*dim+heads)*2*layers*transfers
    previous = 2*heads*dim*2*layers*transfers
    rewrite = previous
    base = reports[183]["prices"]["q4_4"]
    eight = reports[183]["prices"]["q4_8"]
    overhead = dict(edge_delta=proposal+previous+rewrite,aligned_delta=proposal+previous,edge_value=proposal+previous+rewrite)
    charged = {a:base+(overhead[a] if selected[a]["epoch"] else 0) for a in ARMS}
    return dict(parameters=layers*heads*(dim+transfers),parameter_bytes=2*layers*heads*(dim+transfers),
                per_token_gate=proposal,prior_values=previous,rewrite=rewrite,base=base,eight=eight,
                nominal_overhead=overhead,selected_cost=charged,eight_equivalent_byte_ratio=eight/(base+overhead["edge_delta"]))


def price_candidate(d, matched, ledger, reports):
    n = matched["base"]["n"]
    controls = prior_controls(reports,d)
    previous = reports[198]
    for a,v in previous["domains"][d]["stats"].items():
        controls["198_"+a] = (previous["costs"][a],v["kl"],v["nll"],v["matches"])
    for a in ("base","aligned_delta","edge_value"):
        v = matched[a]
        c = ledger["base"] if a=="base" else ledger["selected_cost"][a]
        controls["200_"+a] = (c,v["kl"],v["nll"],v["matches"])
    hits = [(v["price"],1-v["actual_hits"]/n) for v in reports[191]["domains"][d]["sources"].values()]
    c = ledger["selected_cost"]["edge_delta"]
    ours = matched["edge_delta"]
    priced = price_arm(ours,c,controls,hits,n)
    threshold = 1.15*c
    kl_curve = distinct_prices([(v[0],v[1]) for v in controls.values()])
    hit_curve = distinct_prices([(v[0],1-v[3]/n) for v in controls.values()]+hits)
    gate = dict(kl_max=affordable_kl(threshold,kl_curve),
                matches_min=ceil(n*(1-affordable_kl(threshold,hit_curve))-1e-10),
                nll_max=priced["same_cost_best_kl"]["nll"])
    if priced["passes"]!=(ours["kl"]<=gate["kl_max"] and ours["matches"]>=gate["matches_min"]
                          and ours["nll"]<=gate["nll_max"]):
        raise ValueError("Inconsistent cost threshold")
    return dict(priced=priced,gate=gate,control_count=len(controls),extra_hit_only=len(hits))


def main(args):
    folder = args.evidence/"200"
    fit_path, eval_path, rows_path = (folder/n for n in ("fit.jsonl","eval.jsonl","positions.npz"))
    fit, evaluation = read(fit_path), read(eval_path)
    if fit[-1]["kind"]!="complete" or evaluation[-1]["rows_sha"]!=digest(rows_path):
        raise ValueError("Incomplete stages or changed held-out results")
    for record in (fit[0],evaluation[0]):
        for name,want in record["hashes"].items():
            p = Path("scripts")/Path(name).name if Path(name).is_absolute() else Path(name)
            if digest(p)!=want:
                raise ValueError(f"Changed recorded input {name}")
    if any(r.get("recovered") for r in fit):
        original = read(folder/"first_fit.jsonl")
        old_source = hashlib.sha256(gzip.decompress((folder/"first_fit_runner.py.gz").read_bytes())).hexdigest()
        for name,want in original[0]["hashes"].items():
            p = Path("scripts")/Path(name).name if Path(name).is_absolute() else Path(name)
            actual = old_source if p.name=="value_transfer_run.py" else digest(p)
            if actual!=want:
                raise ValueError(f"Changed original training input {name}")
        copied = [r for r in fit if r["kind"]=="epoch" and r["arm"]==ARMS[0]]
        if original[1:]!=copied:
            raise ValueError("Recovered arm records differ from the original log")
    selected = {r["arm"]:r for r in fit if r["kind"]=="selected"}
    if set(selected)!=set(ARMS):
        raise ValueError("Missing training arm")
    inputs = [args.evidence/str(i)/"summary.json" for i in EARLIER]
    reports = {n:json.loads(p.read_text()) for n,p in zip(EARLIER,inputs,strict=True)}
    panel_path = args.evidence/"192"/"positions.npz"
    if digest(panel_path)!=reports[192]["hashes"][str(panel_path)]:
        raise ValueError("Changed independent-seed panel")
    panel = dict(np.load(panel_path,allow_pickle=False))
    rows = dict(np.load(rows_path,allow_pickle=False))
    take = align(rows,keys(panel))
    for a,b in (("target","target"),("teacher","teacher_top"),("base__top","base")):
        np.testing.assert_array_equal(rows[a][take],panel[b])
    continuation_path = args.evidence/"193"/"positions.npz"
    if reports[193]["hashes"][str(continuation_path)]!=digest(continuation_path):
        raise ValueError("Changed same-core continuation")
    with np.load(continuation_path,allow_pickle=False) as previous:
        ci = align(previous,keys(panel))
        for a,b in (("M_phase_4__top","base"),("teacher","teacher_top"),("target","target")):
            np.testing.assert_array_equal(previous[a][ci],panel[b])
        same_core_eight = previous["M_phase_8__top"][ci]
    inputs.append(continuation_path)
    ledger = costs(reports,selected)
    val_ids = np.flatnonzero(rows["domain"]=="validation")
    validation = {a:metrics(rows,val_ids,a) for a in ("base",*ARMS)}
    if ledger["parameters"]!=fit[0]["parameters"] or len(val_ids)!=fit[0]["validation_positions"]:
        raise ValueError("Parameter count or validation split has changed")
    for a in ARMS:
        checkpoint = folder/selected[a]["file"]
        if digest(checkpoint)!=selected[a]["sha"]:
            raise ValueError(f"Changed weights for {a}")
        inputs.append(checkpoint)
        val = validation[a]
        if abs(val["kl"]-selected[a]["score"]["kl"])>1e-6 or val["matches"]!=selected[a]["score"]["hits"]:
            raise ValueError(f"Checkpoint validation failed for {a}")
        scores = [fit[0]["initial_validation"]]+[r["validation"] for r in fit if r.get("arm")==a and r["kind"]=="epoch"]
        if selected[a]["epoch"]!=min(range(len(scores)),key=lambda i:scores[i]["kl"]):
            raise ValueError(f"Unexpected validation selection for {a}")
    domains = {}
    for d in DOMAINS:
        group = panel["domain"]==d
        matched_ids, full_ids = take[group],np.flatnonzero(rows["domain"]==d)
        matched = {a:metrics(rows,matched_ids,a) for a in ("base",*ARMS)}
        for a in matched:
            matched[a]["stable"] = corrections(rows[a+"__top"][matched_ids],panel["base"][group],panel["teacher_top"][group],
                                                panel["ind_teacher"][group],panel["target"][group],panel["document"][group])
        domains[d] = dict(matched=matched,matched_differences=comparisons(rows,matched_ids),
                          whole={a:metrics(rows,full_ids,a) for a in matched},
                          whole_differences=comparisons(rows,full_ids),**price_candidate(d,matched,ledger,reports))
        domains[d]["fixed_output_oracle"] = {
            "base_and_main":oracle_envelope(rows,matched_ids,("base","edge_delta")),
            "all_four":oracle_envelope(rows,matched_ids,("base",*ARMS))}
        domains[d]["stable_rank_repairs"] = stable_ranks(panel,group,rows,matched_ids,same_core_eight)
    audits = [r for r in evaluation if r["kind"]=="audit"]
    if len(audits)!=8 or any(r["future_perturb_max"]!=0 for r in audits):
        raise ValueError("Incomplete causal checks")
    zero_path = folder/"zero.json"
    zero = json.loads(zero_path.read_text())
    eval_script = Path("scripts/value_transfer_eval.py")
    if (zero["source_sha"]!=digest(eval_script) or zero["protocol_sha"]!=digest(args.protocol)
            or {(r["domain"],r["arm"]) for r in zero["checks"]} != {(d,a) for d in DOMAINS for a in ARMS}
            or not all(r["native_equal"] and r["stream_equal"] for r in zero["checks"])):
        raise ValueError("Missing same-shape zero-gate reference")
    paths = [*inputs,fit_path,eval_path,zero_path,rows_path,panel_path,args.protocol,Path("scripts")/Path(__file__).name,eval_script]
    result = dict(ledger=ledger,selected={a:r["epoch"] for a,r in selected.items()},validation=validation,
                  domains=domains,passes_both=all(v["priced"]["passes"] for v in domains.values()),
                  max_reference_error=max(r["reference_error"] for r in evaluation if r["kind"]=="document"),
                  audits=audits,resources=dict(fit=fit[-1],evaluation=evaluation[-1]),
                  hashes={str(p):digest(p) for p in paths})
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("protocol",type=Path)
    main(parser.parse_args())
