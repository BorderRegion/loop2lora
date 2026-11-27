"""Bound greedy decisions at the causal addresses and count the teachers' cheapest KL repairs."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit

from branch_odds import Tree, clipped, drift, intervals, leaves
from branch_odds_price import SOURCES
from logit_direction import digest, read
from quantized_membership_report import vocab_rows
from sparse_score_bound import from_bits
from stable_depth_decisions import DOMAINS, keys


def extremal(s,at,lo,hi,rank):
    """Drive all target ancestors toward the target; minimize the worst leaf in each sibling."""
    n = s.n
    heap = at+1
    selected = s.odds[at].copy()
    rival = np.zeros(n)
    rival[rank] = -np.inf
    start = n//2
    while start:
        stop = 2*start
        l,r = rival[::2].copy(),rival[1::2].copy()
        j,k = np.searchsorted(heap,[start,stop])
        nodes = heap[j:k]-start
        l += s.log_left[start-1:stop-1]
        r += s.log_right[start-1:stop-1]
        if j<k:
            # In log coordinates, matching the two child maxima requires log-odds log(B/A).
            z = np.clip(rival[1::2][nodes]-rival[::2][nodes],lo[j:k],hi[j:k])
            parent = rank//(n//start)
            on_path = nodes==parent
            if np.any(on_path):
                went_right = (rank//(n//stop))%2
                z[on_path] = (lo[j:k] if went_right else hi[j:k])[on_path]
            selected[j:k] = z
            l[nodes] = rival[::2][nodes]-np.logaddexp(0.,-z)
            r[nodes] = rival[1::2][nodes]-np.logaddexp(0.,z)
        rival = np.maximum(l,r)
        start //= 2
    lp = leaves(s.lp,at,s.odds[at],selected)
    gap = float(lp[rank]-rival[0])
    numerical = max(lp[:rank].max(initial=-np.inf),lp[rank+1:].max(initial=-np.inf))
    err = max(abs(float(rival[0])-numerical),abs(float(np.exp(lp).sum())-1))
    if err>2e-10:
        raise ValueError(f"Minimax recursion differs from the full vocabulary: {err}")
    return selected,gap,lp,err


def lp_tests():
    rng = np.random.default_rng(20502)
    errors = []
    for n in (4,8,16):
        for j in range(12):
            b,s = [Tree(rng.normal(size=n)) for _ in range(2)]
            at = np.sort(rng.choice(n-1,size=(n-1)//2,replace=False))
            end = b.odds[at]+3*drift(b.odds[at],s.odds[at])
            lo,hi = np.minimum(b.odds[at],end),np.maximum(b.odds[at],end)
            target = j%n
            _,gap,_,_ = extremal(s,at,lo,hi,target)
            lower,upper = expit(s.odds),expit(s.odds)
            lower[at],upper[at] = expit(lo),expit(hi)
            matrix = []
            for a,(left,mid,right) in enumerate(zip(*intervals(np.arange(n-1),n),strict=True)):
                lhs = np.zeros(n+1)
                lhs[left:right] -= upper[a]
                lhs[left:mid] += 1
                matrix.append(lhs)
                lhs = np.zeros(n+1)
                lhs[left:right] += lower[a]
                lhs[left:mid] -= 1
                matrix.append(lhs)
            for v in range(n):
                if v!=target:
                    lhs = np.zeros(n+1)
                    lhs[v],lhs[-1] = 1.,-1.
                    matrix.append(lhs)
            objective = np.zeros(n+1)
            objective[-1] = 1.
            bounds = [(0,None)]*(n+1)
            bounds[target] = (1.,1.)
            sol = linprog(objective,A_ub=matrix,b_ub=np.zeros(len(matrix)),bounds=bounds,method="highs")
            if not sol.success:
                raise ValueError(sol.message)
            errors.append(abs(gap+np.log(sol.fun)))
    if max(errors)>1e-9:
        raise ValueError("Independent leaf-space LP gives a different optimal odds ratio")
    return dict(cases=len(errors),maximum_error=max(errors))


def count_needed(cumulative,base,threshold,n):
    need = (base-threshold)*n
    if need<=0:
        return dict(count=0,after=base)
    if cumulative[-1]<need:
        return dict(count=None,all_nodes_floor=float(base-cumulative[-1]/n))
    at = int(np.searchsorted(cumulative,need))
    before,after = float(base-(cumulative[at-1] if at else 0.)/n),float(base-cumulative[at]/n)
    if not after<=threshold<before:
        raise ValueError("Minimum number of corrections does not bracket the threshold")
    return dict(count=at+1,before=before,after=after)


def counts(gains,base,thresholds):
    n = len(gains)
    gains.sort(axis=1)
    uniform = np.cumsum(gains.sum(axis=0)[::-1])
    flat = gains.ravel()
    flat.sort()
    pooled = np.cumsum(flat[::-1])
    if abs(uniform[-1]-pooled[-1])>2e-8:
        raise ValueError("Pooled ordering changed total available improvement")
    return {k:dict(uniform=count_needed(uniform,base,t,n),pooled=count_needed(pooled,base,t,n),
                   all_nodes_floor=float(base-uniform[-1]/n)) for k,t in thresholds.items()}


def main(args):
    start = perf_counter()
    f = args.root/"205"
    cap = read(args.root/"183"/"capture.jsonl")
    first = read(f/"run.jsonl")
    if first[-1]["rows_sha"]!=digest(f/"positions.npz"):
        raise ValueError("Primary evidence changed")
    rows = dict(np.load(f/"positions.npz",allow_pickle=False))
    fees = json.loads((f/"preflight.json").read_text())
    reference_ids = keys(rows)
    tests = lp_tests()
    reports,decisions = {},[]
    error = 0.
    for domain in DOMAINS:
        docs = [r for r in cap if r.get("domain")==domain]
        ix = np.flatnonzero(rows["domain"]==domain)
        types = ("bounded","ray","free")
        bank = {s:{k:np.empty((len(ix),65535)) for k in types} for s in SOURCES}
        for local,(key,early,true,raw,t) in enumerate(vocab_rows(docs,args.scratch,args.teacher)):
            i = ix[local]
            if key!=reference_ids[i]:
                raise ValueError("Reference IDs changed")
            order = np.argsort(-early,kind="stable")
            b,u = Tree(early[order]),Tree(true[order])
            rank = int(rows["teacher_rank4"][i])-1
            y = int(rows["teacher"][i])
            if order[rank]!=y:
                raise ValueError("Target rank and word differ")
            result = dict(domain=domain,document=key[1],position=key[2])
            for source in SOURCES:
                s = Tree(from_bits(raw[source][t])[order])
                d = drift(b.odds,s.odds)
                loss = u.against(s)
                bound = clipped(b.odds,d,u.odds)
                ray = np.where((u.odds-b.odds)*d>0.,u.odds,b.odds)
                for label,after in (("bounded",u.against_odds(bound)),("ray",u.against_odds(ray)),("free",0.)):
                    bank[source][label][local] = np.maximum(0.,loss-after)
                for method in ("move","mass","mirror"):
                    key0 = source+"_"+("move" if method=="mirror" else method)
                    at = rows[key0+"__nodes"][i].astype(np.int64)-1
                    m,delta = s.odds[at],d[at]
                    np.testing.assert_allclose(rows[key0+"__s"][i],m,atol=1e-11,rtol=0.)
                    begin,end = (m+delta,m-2*delta) if method=="mirror" else (b.odds[at],b.odds[at]+3*delta)
                    opt,gap,lp,err = extremal(s,at,np.minimum(begin,end),np.maximum(begin,end),rank)
                    error = max(error,err)
                    word = np.empty_like(lp)
                    word[order] = lp
                    baseline = rows[source+"__top"][i]==y
                    if baseline and gap < -2e-10:
                        raise ValueError("The feasible interval excluded the original correct word")
                    name = source+"_"+method
                    result[name+"__odds"] = opt
                    result[name+"__gap"] = gap
                    result[name+"__witness"] = bool(baseline or int(word.argmax())==y)
                    result[name+"__strict_or_original"] = bool(baseline or gap>2e-10)
                    result[name+"__permissive"] = bool(baseline or gap>=-2e-10)
            decisions.append(result)
        detail = {}
        for s in SOURCES:
            detail[s] = {}
            base = float(rows[s+"__kl"][ix].mean())
            thresholds = {k:fees[domain][s][k]["maximum_kl"] for k in ("perfect","free_postprocessing")}
            for k in types:
                detail[s][k] = counts(bank[s].pop(k),base,thresholds)
                want = 0. if k=="free" else rows[s+"__all_"+k+"_floor"][ix].mean()
                if abs(detail[s][k]["perfect"]["all_nodes_floor"]-want)>1e-9:
                    raise ValueError("Global budget curve differs from the measured unrestricted floor")
        reports[domain] = detail
        del bank
    src = {p.name:digest(p) for p in (args.protocol,f/"positions.npz",f/"preflight.json",Path(__file__),
                                     Path(__file__).with_name("branch_odds.py"))}
    dest = f/"greedy.npz"
    with dest.open("xb") as fp:
        np.savez_compressed(fp,**{k:np.stack([r[k] for r in decisions]) for k in decisions[0]})
    seconds = perf_counter()-start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if rss>4*2**30 or seconds>150 or dest.stat().st_size>3*2**20:
        raise RuntimeError("Decision audit exceeded its registered CPU resources")
    print(json.dumps(dict(domains=reports,lp_tests=tests,max_leaf_error=error,seconds=seconds,peak_rss=rss,
                          sha=digest(dest),hashes=src),indent=2,allow_nan=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","scratch","teacher","protocol"):
        cli.add_argument(name,type=Path)
    main(cli.parse_args())
