"""Test signed initial-state cancellation and certify full-vocabulary greedy interpolation."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from candidate_channel_capture import read_head
from logit_direction import (Interval, digest, integer_scores, interval, most_overlap,
                              read, witnesses)
from source_additivity import affordable_kl, min_cost
from sparse_score_bound import from_bits, logprob
from terminal_direction_scaling import cpu_bf, scores


def bounded_intersection(fit):
    if fit is None:
        return None
    lo = max(-1,fit.low) if fit.low is not None else -1
    hi = min(0,fit.high) if fit.high is not None else 0
    left = bool(lo==fit.low and fit.low_open)
    right = bool(hi==fit.high and fit.high_open)
    if hi<lo or (hi==lo and (left or right)):
        return None
    return Interval(Fraction(lo),Fraction(hi),left,right)


def integer_top(previous,current,coefficient):
    old,now = integer_scores(previous,current)
    p,q = coefficient.numerator,coefficient.denominator
    limit = int(np.max(np.abs(now)))*q + int(np.max(np.abs(now-old)))*abs(p)
    if limit >= 2**62:
        old,now = old.astype(object),now.astype(object)
    return int(np.argmax(q*now+p*(now-old)))


def document_rows(doc, root, w):
    path = root/doc["file"]
    if digest(path)!=doc["sha"]:
        raise ValueError("Different signed-state snapshot")
    with np.load(path,allow_pickle=False) as raw:
        h = {name:cpu_bf(raw[name]) for name in ("bf4","bf8","q4","single4","single8")}
        data = {k:raw[k] for k in ("label","teacher","shallow","position")}
    for start in range(0,len(data["label"]),24):
        s = slice(start,start+24)
        endpoints = {}
        for name in ("q4","bf8","bf4"):
            for lane in range(4):
                endpoints[name+str(lane)] = scores(h[name][lane,s],w)
        for name in ("single4","single8"):
            endpoints[name] = scores(h[name][s],w)
        for i in range(len(endpoints["single4"])):
            j = start+i
            yield ({k:from_bits(v[i]) for k,v in endpoints.items()},
                   {k:int(v[j]) for k,v in data.items()})


def row_witnesses(v, targets):
    bounds, raw = {},{}
    for family,other in (("anti","q41"),("ind","q42")):
        for kind,word in targets.items():
            key = family+"_"+kind
            witness = witnesses(v[other],v["q40"],word)
            bounds[key] = bounded_intersection(interval(witness))
            raw[key] = witness
    return bounds,raw


def evaluate_row(v,identity,targets,bounds,coefs):
    y,label = targets["same"],identity["label"]
    refs = {k:logprob(v[source]) for k,source in (("same","single8"),("ind","bf82"))}
    q = {k:np.exp(lp) for k,lp in refs.items()}
    values = {name:(v[source],int(v[source].argmax())) for name,source in (
        ("single4","single4"),("plus","q40"),("minus","q41"),("independent","q42"),
        ("zero","q43"),("bf4_plus","bf40"),("bf4_zero","bf43"),
        ("bf8_minus","bf81"),("bf8_independent","bf82"),("bf8_zero","bf83"))}
    for family,other in (("anti","q41"),("ind","q42")):
        for mode,beta in (("mean",Fraction(-1,2)),("fit",coefs[family+"_same"]),
                          ("fit_ind_teacher",coefs[family+"_ind"])):
            logits = v["q40"] + float(beta)*(v["q40"]-v[other])
            top = integer_top(v[other],v["q40"],beta)
            for kind,word in targets.items():
                lim = bounds[family+"_"+kind]
                if (top==word) != (lim is not None and lim.contains(beta)):
                    raise ValueError("Tight greedy interval differs from exact all-word comparison")
            values[family+"_"+mode] = (logits,top)
    record = dict(teacher=y,ind_teacher=targets["ind"],target=label,original_shallow=identity["shallow"],
                  cpu_teacher=int(v["single8"].argmax()),batch_teacher=int(v["bf80"].argmax()),
                  bf4_minus_top=int(v["bf41"].argmax()),bf4_ind_top=int(v["bf42"].argmax()))
    for name,(logits,top) in values.items():
        lp = logprob(logits)
        record[name+"__top"] = top
        record[name+"__nll"] = -lp[label]
        for kind in refs:
            record[name+"__kl_"+kind] = q[kind] @ (refs[kind]-lp)
    order = np.argsort(-v["single4"],kind="stable")[:2]
    def gap(source):
        return v[source][order[0]]-v[source][order[1]]
    for family,shallow in (("native","bf4"),("merged","q4")):
        dplus = gap("bf80")-gap(shallow+"0")
        dminus = gap("bf81")-gap(shallow+"1")
        even,odd = (dplus+dminus)/2,(dplus-dminus)/2
        if abs(even**2+odd**2-(dplus**2+dminus**2)/2)>1e-10:
            raise ValueError("Even/odd square decomposition failed")
        record[family+"_even_sq"],record[family+"_odd_sq"] = even**2,odd**2
    for k,fit in bounds.items():
        record[k+"_reachable"] = fit is not None
    return record


def report(rows,domain,previous,branch,held_fits):
    mask = rows["domain"]==domain
    t,ind,label = (rows[k][mask] for k in ("teacher","ind_teacher","target"))
    n = len(t)
    stats = {}
    for key in rows:
        if not key.endswith("__top"):
            continue
        name = key.split("__")[0]
        top = rows[key][mask]
        stats[name] = dict(matches=int((top==t).sum()),ind_matches=int((top==ind).sum()),
            text_matches=int((top==label).sum()),nll=float(rows[name+"__nll"][mask].mean()),
            kl=float(rows[name+"__kl_same"][mask].mean()),ind_kl=float(rows[name+"__kl_ind"][mask].mean()))
    b = previous["prices"]["merged_q4_phase"]
    controls = [(previous["prices"][a],1-s["matches"]/n)
                for a,s in previous["domains"][domain]["metrics"].items()
                if a in previous["prices"] and "oracle" not in a and not a.startswith("ideal")]
    controls.extend((s["price"],1-s["matches"]/n) for s in branch["domains"][domain]["matched"]["policies"].values())
    fixed = sorted(controls+[(b,1-stats[a]["matches"]/n) for a in
                             ("single4","plus","independent","zero","ind_mean","ind_fit")])
    best = {}
    for k,intervals in held_fits.items():
        common,coef = most_overlap(intervals)
        reach = int(rows[k+"_reachable"][mask].sum())
        best[k] = dict(max_matches=reach,best_common=common,coef=str(coef))
        if k.endswith("_same"):
            best[k]["reach_matrix_ratio"] = min_cost(1-reach/n,fixed)/b
    for a in ("anti_mean","anti_fit","ind_mean","ind_fit","zero"):
        stats[a]["matched_matrix_ratio"] = min_cost(1-stats[a]["matches"]/n,fixed)/b
    decomposition = {}
    for name in ("native","merged"):
        even,odd = (rows[name+"_"+k][mask].sum() for k in ("even_sq","odd_sq"))
        decomposition[name] = dict(even_sum=even,odd_sum=odd,fraction_odd=odd/(even+odd))
    return dict(positions=n,stats=stats,intervals=best,error_decomposition=decomposition,
        required_matches=int(np.ceil(n*(1-affordable_kl(1.15*b,fixed))-1e-10)),
        cpu_original_teacher_disagreements=int((rows["cpu_teacher"][mask]!=t).sum()),
        cpu_original_shallow_disagreements=int((rows["single4__top"][mask]!=rows["original_shallow"][mask]).sum()),
        paired_deep_seed_disagreements=int((rows["batch_teacher"][mask]!=rows["bf8_minus__top"][mask]).sum()),
        paired_shallow_seed_disagreements=int((rows["plus__top"][mask]!=rows["minus__top"][mask]).sum()))


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    cap = read(args.capture)
    quant,branch = (json.loads(p.read_text()) for p in (args.quant,args.branch))
    if (cap[-1]["kind"]!="complete" or cap[-1]["positions"]!=1664
            or cap[0]["hashes"][str(args.protocol)]!=digest(args.protocol)
            or cap[0]["hashes"][str(args.reference)]!=digest(args.reference)
            or quant["hashes"][str(args.reference)]!=digest(args.reference)):
        raise ValueError("Incomplete capture or different baseline")
    w = read_head(args.model)
    names = ("anti_same","anti_ind","ind_same","ind_ind")
    fit = {k:[] for k in names}
    by_domain = {d:{k:[] for k in names} for d in ("wiki_test","pg19")}
    coefs,calibration = {},{}
    records = []
    with args.witnesses.open("x",buffering=1) as file:
        for doc in cap[1:-1]:
            d = doc["domain"]
            if d!="validation" and not coefs:
                for k,data in fit.items():
                    hits,coeff = most_overlap(data)
                    if not -1<=coeff<=0 or len(data)!=768:
                        raise ValueError("Invalid convex mixture on independent calibration")
                    coefs[k] = coeff
                    calibration[k] = dict(matches=hits,coef=str(coeff),value=float(coeff))
            for values,info in document_rows(doc,args.scratch,w):
                targets = dict(same=info["teacher"],ind=int(values["bf82"].argmax()))
                bounds,raw = row_witnesses(values,targets)
                loc = dict(domain=d,document=doc["i"],position=info["position"])
                file.write(json.dumps(loc|raw,separators=(",",":"),allow_nan=False)+"\n")
                if d=="validation":
                    for k in names:
                        fit[k].append(bounds[k])
                else:
                    records.append(loc|evaluate_row(values,info,targets,bounds,coefs))
                    for k in names:
                        by_domain[d][k].append(bounds[k])
    rows = {k:np.array([rec[k] for rec in records]) for k in records[0]}
    ref = np.load(args.reference,allow_pickle=False)
    for a,b in (("teacher","teacher_top"),("domain","domain"),("document","document"),
                ("position","position"),("target","target"),("original_shallow","merged_q4_phase__top")):
        if not np.array_equal(rows[a],ref[b]):
            raise ValueError("Scored different tokens or teacher IDs")
    domains = {d:report(rows,d,quant,branch,by_domain[d]) for d in by_domain}
    with args.rows.open("xb") as f:
        np.savez_compressed(f,**rows)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak>4*2**30 or args.rows.stat().st_size+args.witnesses.stat().st_size>4*2**20:
        raise MemoryError("Registered analysis cap exceeded")
    paths = (args.capture,args.reference,args.quant,args.branch,args.protocol,args.witnesses,args.rows,
             Path(__file__),Path(__file__).with_name("logit_direction.py"))
    print(json.dumps(dict(revision=cap[0]["revision"],wiki_revision=cap[0]["wiki_revision"],
        calibration=calibration,domains=domains,seconds=perf_counter()-start,peak_bytes=peak,
        hashes={str(p):digest(p) for p in paths}),indent=2,allow_nan=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","capture","reference","quant","branch","scratch","protocol","witnesses","rows"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
