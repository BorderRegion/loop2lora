"""Audit native controls and compare midpoint interventions at both corpora's achieved quality."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from statistics import mean

from logit_direction import digest, read
from matched_response_cost import optimize, qmean, quality
from observed_successors_report import interval


def report(root):
    paths = {n:root/p for n,p in dict(raw="151/outcomes.jsonl", fit="151/fit.json", cal="151/calibration.json",
            old="132/sources.jsonl", matched="144/matched.json", cost="131/bounds.json").items()}
    raw, old = (read(paths[n]) for n in ("raw","old"))
    fit, cal, prior, book = (json.loads(paths[n].read_text()) for n in ("fit","cal","matched","cost"))
    if (raw[-1].get("positions")!=3584 or raw[0]["fit_sha256"]!=digest(paths["fit"])
            or raw[0]["reference_sha256"]!=digest(paths["old"]) or raw[0]["calibration_sha256"]!=digest(paths["cal"])
            or prior["inputs_sha256"]["131/bounds.json"]!=digest(paths["cost"])):
        raise ValueError("incomplete or mismatched evidence")
    def tables(rows):
        docs = {(r["corpus"],r["i"]):r for r in rows if r["kind"]=="document"}
        arms = {(r["corpus"],r["i"],r["arm"]):r for r in rows if r["kind"]=="arm"}
        if len(arms)!=sum(r["kind"]=="arm" for r in rows) or len(docs)!=24:
            raise ValueError("missing or duplicated records")
        return docs, arms
    docs, arms = tables(raw)
    refdocs, refs = tables(old)
    methods = sorted({k[2] for k in arms})
    if set(docs)!=set(refdocs) or len(arms)!=len(methods)*len(docs):
        raise ValueError("mismatched documents or incomplete arms")
    for key,doc in docs.items():
        for field in ("token_sha256","seed","labels","pair"):
            if doc[field]!=refdocs[key][field]:
                raise ValueError("reference prefix differs")
        for name in ("native4","native5","native6","native8"):
            a,b=arms[(*key,name)],refs[(*key,name)]
            if (a["chosen"]!=b["chosen"] or a["margin"]!=b["margin"]
                    or any(max(abs(x-y) for x,y in zip(a[f],b[f],strict=True))>1e-5 for f in ("kl","nll"))):
                raise ValueError("native score changed")
    domains, qualities = {}, {n:[] for n in methods}
    for corpus in ("wiki_test","pg19"):
        keys = sorted(k for k in docs if k[0]==corpus)
        n = sum(len(docs[k]["labels"]) for k in keys)
        scores, errors = {}, {}
        for name in methods:
            each = [quality(arms,k,name,arms[(*k,"native8")]["chosen"]) for k in keys]
            avg = [qmean(col) for col in zip(*each,strict=True)]
            qualities[name].extend(avg)
            scores[name] = dict(kl=float(avg[0]), nll=float(avg[1]), teacher_matches=int((1-avg[2])*n))
        for name in docs[keys[0]]["reconstruction"]:
            vals = [docs[k]["reconstruction"][name] for k in keys]
            energy = sum(r["target_energy"] for r in vals)
            errors[name] = {f:sum(r[f]*r["target_energy"] for r in vals)/energy for f in ("diagonal","learned","projected")}
        pairs = {}
        for a,b in (("motion","plain"),("motion","scrambled"),("motion","late"),("motion","native5"),
                     ("motion","native6"),("projected_mid","native6"),("motion_past","native5"),
                     ("motion_current","native5"),("ideal_past","native5"),("ideal_current","native5")):
            diff = [mean(arms[(*k,a)]["kl"])-mean(arms[(*k,b)]["kl"]) for k in keys]
            pairs[a+"_minus_"+b] = dict(mean=mean(diff), doc_interval=interval(diff))
        splits = {}
        for route,joint in (("motion","motion"),("ideal","native7")):
            base = scores["native5"]["kl"]
            combined = base-scores[joint]["kl"]
            current, past = (base-scores[route+"_"+f]["kl"] for f in ("current","past"))
            splits[route] = dict(joint_gain=combined, current_gain=current, past_gain=past,
                                 interaction=combined-current-past)
        audits = [a for k in keys for a in docs[k]["attention_audits"]]
        domains[corpus] = dict(positions=n, documents=len(keys), scores=scores, paired_kl=pairs,
            reconstruction=errors, gain_split=splits, explicit_checks=len(audits),
            max_attention_delta=max(a["delta"] for a in audits), max_attention_output=max(a["output"] for a in audits),
            max_midpoint_relative=max(docs[k]["relative_midpoint"] for k in keys),
            max_first_logit=max(docs[k]["first_max_logit"] for k in keys))
    for key in ("native4","native5","native6","native8"):
        if max(abs(x-y) for x,y in zip(qualities[key],prior["quality"][key],strict=True))>3e-6:
            raise ValueError("ordinary mixture scores use different trajectories")
    qualities["merged4"] = list(map(Q,prior["quality"]["merged4"]))
    prices = book["cost_bytes"].copy()
    prices["native7"] = 2*prices["native6"] - prices["native5"]
    variants = ["native4","native5","native6","native7","native8"]
    paid = prices["native5"] + fit["training"]["motion"]["inference_parameter_bytes"]
    bounds = {}
    for name, menu in (("ordinary",variants),("with_merged",[*variants,"merged4"])):
        info = optimize(qualities, prices, menu, "motion")
        bounds[name] = dict(**info, ratio_to_matrix_cost=info["mean_GB"]*1e9/paid)
    return dict(revision=cal["revision"], files_sha256={k:digest(v) for k,v in paths.items()},
                collection_seconds=cal["seconds"], fit_seconds=fit["seconds"], evaluation_seconds=raw[-1]["seconds"],
                calibration_positions=cal["positions"], corpora=domains, matched=bounds, motion_matrix_bytes=paid,
                native5_bytes=prices["native5"], native6_bytes=prices["native6"], native7_bytes=prices["native7"],
                extra_logical_kv_per_prefix_token=4*2*5280*2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(report(parser.parse_args().root),indent=2,allow_nan=False))
