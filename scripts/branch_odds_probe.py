"""Test whether two observed loops reveal which conditional vocabulary odds need correction."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.special import expit

from branch_odds import COUNT, LIMIT, ZERO, Tree, actual_metrics, calibrate, categories, clipped, drift, largest, leaves, toy_check
from branch_odds_price import SOURCES
from logit_direction import digest, read
from quantized_membership_report import vocab_rows
from sparse_score_bound import from_bits, logprob
from stable_depth_decisions import DOMAINS, keys


def save_metrics(row,name,m):
    for k,v in m.items():
        row[name+"__"+k] = v


def read_addresses(row,name,i,b,s,u,d):
    row[name+"__nodes"] = (i+1).astype(np.uint16)
    row[name+"__b"] = b.odds[i]
    row[name+"__s"] = s.odds[i]
    row[name+"__u"] = u.odds[i]
    row[name+"__mass"] = u.mass[i]
    row[name+"__bin"] = categories(i,s.mass[i],d[i],b.n).astype(np.uint8)


def evaluate_observation(row,name,b,s,u,order,label):
    if b.n!=65536:
        raise ValueError("Unexpected vocabulary")
    d = drift(b.odds,s.odds)
    forward = s.against(b)
    baseline_loss = u.against(s)
    initial = actual_metrics(s.lp,u.lp,order,label)
    save_metrics(row,name,initial)
    if abs(initial["kl"]-baseline_loss.sum())>2e-10:
        raise ValueError("KL failed the complete vocabulary chain rule")
    optimum = clipped(b.odds,d,u.odds)
    bounded_gain = baseline_loss-u.against_odds(optimum)
    ray = np.where((u.odds-b.odds)*d>0.,u.odds,b.odds)
    ray_gain = baseline_loss-u.against_odds(ray)
    if min(bounded_gain.min(),ray_gain.min()) < -2e-11:
        raise ValueError("Projected set excluded the observed baseline")
    variance = s.left*s.right/s.mass
    movement,uncertainty = largest(forward,COUNT),largest(variance,COUNT)
    best_i,free_i,ray_i = [largest(g,COUNT) for g in (bounded_gain,baseline_loss,ray_gain)]
    for key,at in (("move",movement),("mass",uncertainty)):
        read_addresses(row,name+"_"+key,at,b,s,u,d)
    row[name+"__best_nodes"] = (best_i+1).astype(np.uint16)
    row[name+"__ray_nodes"] = (ray_i+1).astype(np.uint16)
    row[name+"__free_nodes"] = (free_i+1).astype(np.uint16)
    for key,at,z,gain in (("move_bound",movement,optimum,bounded_gain),("mass_bound",uncertainty,optimum,bounded_gain),
                          ("move_free",movement,u.odds,baseline_loss),("mass_free",uncertainty,u.odds,baseline_loss),
                          ("best_bound",best_i,optimum,bounded_gain),("best_free",free_i,u.odds,baseline_loss),
                          ("best_ray",ray_i,ray,ray_gain)):
        lp = leaves(s.lp,at,s.odds[at],z[at])
        m = actual_metrics(lp,u.lp,order,label)
        err = abs(m["kl"]-(initial["kl"]-gain[at].sum()))
        if err>2e-10:
            raise ValueError(f"Conditional and direct full-vocabulary KL differ: {err}")
        save_metrics(row,name+"_"+key,m)
        row["max_direct_error"] = max(err,row["max_direct_error"])
    row[name+"__all_bounded_floor"] = float((baseline_loss-bounded_gain).sum())
    row[name+"__all_ray_floor"] = float((baseline_loss-ray_gain).sum())
    row[name+"__even_free_ambiguous_floor"] = float((baseline_loss-ray_gain)[d!=0].sum())
    row[name+"__motion_mass_overlap"] = len(np.intersect1d(movement,uncertainty))
    row[name+"__motion_best_overlap"] = len(np.intersect1d(movement,best_i))
    row[name+"__pair_odds"] = float(s.odds[b.n//2-1])
    row[name+"__global_kl4to6"] = float(forward.sum())


def coefficients(rows):
    fitted = {}
    for d in DOMAINS:
        mask = rows["domain"]!=d
        fit = {}
        for s in SOURCES:
            for address in ("move","mass"):
                key = s+"_"+address
                b,m,u,w,c = [rows[key+"__"+k][mask].ravel() for k in ("b","s","u","mass","bin")]
                delta = drift(b,m)
                left,right = w*expit(u),w*expit(-u)
                actual = {}
                for kind,cat,count in (("bins",c,30),("common",np.zeros_like(c),1)):
                    a,residual = calibrate(b,delta,left,right,cat,count)
                    if residual>2e-8:
                        raise ValueError("Calibration stationarity or inequality check failed")
                    actual[kind] = dict(alpha=a.tolist(),applied_nodes=np.bincount(cat,minlength=count).tolist(),
                                        kkt=residual)
                fit[key] = actual
        fitted[d] = fit
    return fitted


def replay(row,rows,index,fit,s,order,ls,lt,label):
    for address in ("move","mass"):
        key = s+"_"+address
        at,b,m,c = [rows[key+"__"+k][index] for k in ("nodes","b","s","bin")]
        at = at.astype(np.int64)-1
        delta = drift(b,m)
        for method,group in (("common",np.zeros_like(c)),("bins",c)):
            alpha = np.asarray(fit[key][method]["alpha"])[group]
            predicted = b+alpha*delta
            save_metrics(row,key+"_"+method,actual_metrics(leaves(ls,at,m,predicted),lt,order,label))


def main(args):
    start = perf_counter()
    cap = read(args.root/"183"/"capture.jsonl")
    panel_path = args.root/"183"/"metrics.npz"
    panel = dict(np.load(panel_path,allow_pickle=False))
    ids = keys(panel)
    if cap[-1]["metrics_sha256"]!=digest(panel_path) or len(ids)!=896 or len(set(ids))!=896:
        raise ValueError("Expected 896 distinct matched ordinary endpoints")
    if cap[0]["revision"]!="bb6621b65e90b6a4b9b29ef88dc83866d450470c":
        raise ValueError("Different frozen checkpoint")
    tests = toy_check()
    records = []
    raw = lambda: vocab_rows(cap[1:-1],args.scratch,args.teacher)
    limits = lambda: (perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    def guard():
        elapsed,rss = limits()
        if elapsed>240 or rss>4*2**30:
            raise RuntimeError(f"Registered CPU budget exceeded at {elapsed:.1f}s, {rss} bytes")
    with (args.out/"run.jsonl").open("x",buffering=1) as log:
        def emit(**r):
            print(json.dumps(r,separators=(",",":"),allow_nan=False),file=log)
        paths = (args.root/"183"/"capture.jsonl",panel_path,args.root/"205"/"preflight.json",args.protocol,
                 *[Path(__file__).with_name(k) for k in ("branch_odds.py","branch_odds_probe.py","branch_odds_price.py")])
        emit(kind="setup",revision=cap[0]["revision"],wiki_revision=cap[0]["wiki_revision"],wiki_sha=cap[0]["wiki_sha256"],
             pg_sha=cap[0]["books_sha256"],numpy=np.__version__,count=COUNT,multiplier_limit=LIMIT,zero=ZERO,
             toy=tests,hashes={str(p):digest(p) for p in paths})
        for index,(key,early,teacher,pack,t) in enumerate(raw()):
            if key!=ids[index]:
                raise ValueError("Changed raw order")
            order = np.argsort(-early,kind="stable")
            b,u = Tree(early[order]),Tree(teacher[order])
            label = int(panel["target"][index])
            top = int(teacher.argmax())
            row = dict(domain=key[0],document=key[1],position=key[2],target=label,teacher=top,
                       top2=order[:2].astype(np.int32),teacher_rank4=int(np.flatnonzero(order==top)[0])+1,
                       odds4=float(early[order[0]]-early[order[1]]),true_pair_odds=float(teacher[order[0]]-teacher[order[1]]),
                       max_direct_error=0.)
            if top!=panel["teacher_top"][index]:
                raise ValueError("Different full-precision teacher")
            for source in SOURCES:
                s = Tree(from_bits(pack[source][t])[order])
                evaluate_observation(row,source,b,s,u,order,label)
            for arm in ("q4_4","q4_8"):
                lp = b.lp if arm=="q4_4" else logprob(from_bits(pack[arm][t])[order])
                save_metrics(row,arm,actual_metrics(lp,u.lp,order,label))
            for name in ("q4_4","q4_8",*SOURCES):
                if (row[name+"__top"]!=panel[name+"__top"][index] or
                        max(abs(row[name+"__"+k]-panel[name+"__"+k][index]) for k in ("kl","nll"))>3e-5):
                    raise ValueError("Ordinary or anchored reference differs")
            records.append(row)
            if index+1==len(ids) or key[:2]!=ids[index+1][:2]:
                emit(kind="document",domain=key[0],i=key[1],positions=t+1,checked=index+1,seconds=limits()[0])
                guard()
        rows = {k:np.stack([r[k] for r in records]) for k in records[0]}
        fit = coefficients(rows)
        emit(kind="calibration",training_domain={d:next(k for k in DOMAINS if k!=d) for d in DOMAINS},coefficients=fit)
        live = []
        for index,(key,early,teacher,pack,t) in enumerate(raw()):
            if key!=ids[index]:
                raise ValueError("Replay order changed")
            order = np.argsort(-early,kind="stable")
            lt = logprob(teacher[order])
            row = {}
            for source in SOURCES:
                ls = logprob(from_bits(pack[source][t])[order])
                replay(row,rows,index,fit[key[0]],source,order,ls,lt,int(rows["target"][index]))
            live.append(row)
            if index%64==0:
                guard()
        rows.update({k:np.stack([r[k] for r in live]) for k in live[0]})
        dest = args.out/"positions.npz"
        with dest.open("xb") as f:
            np.savez_compressed(f,**rows)
        guard()
        if dest.stat().st_size>12*2**20:
            raise ValueError("Evidence budget exceeded")
        elapsed,rss = limits()
        emit(kind="complete",positions=len(records),seconds=elapsed,peak_rss=rss,rows_sha=digest(dest),bytes=dest.stat().st_size)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","scratch","teacher","protocol","out"):
        cli.add_argument(name,type=Path)
    main(cli.parse_args())
