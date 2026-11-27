"""Exact greedy reach and globally calibrated thresholds for a bounded monotone score change."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from logit_direction import digest, read
from quantized_membership_report import SOURCES, vocab_rows
from source_additivity import affordable_kl, min_cost
from sparse_score_bound import from_bits


BOOST = 1.7


def eligible(scores, amount):
    h = scores.argmax()
    ids = np.arange(len(scores))
    pool = np.flatnonzero((scores+amount>scores[h]) | ((scores+amount==scores[h]) & (ids<=h)))
    return pool[np.lexsort((pool,-scores[pool]))]


@dataclass(frozen=True)
class SuccessRange:
    # Success is base + sign on (low, high]. No distinct endpoints means a constant.
    base: int
    sign: int = 0
    low: float = 0.
    high: float = 0.

    def hit(self, value):
        return self.base if value is None else self.base+self.sign*(self.low<value<=self.high)

    def reachable(self):
        return bool(self.base or self.sign>0)


def success_range(ids, values, target):
    loc = np.flatnonzero(ids==target)
    if not len(loc):
        return SuccessRange(0)
    i = int(loc[0])
    if i==0:
        high = float(values[1:].max()) if len(values)>1 else float(values[0])
        return (SuccessRange(1,-1,float(values[0]),high) if high>values[0] else SuccessRange(1))
    low,high = float(values[:i].max()),float(values[i])
    return SuccessRange(0,1,low,high) if low<high else SuccessRange(0)


def emit_word(ids, values, threshold):
    if threshold is None:
        return int(ids[0])
    passing = np.flatnonzero(values>=threshold)
    return int(ids[passing[0]]) if len(passing) else int(ids[0])


def best_threshold(ranges):
    base = sum(r.base for r in ranges)
    changes = defaultdict(int)
    for r in ranges:
        if r.sign:
            changes[r.low] += r.sign
            changes[r.high] -= r.sign
    knots = sorted(changes)
    best,chosen,running = base,None,base
    for low,high in zip(knots,knots[1:]):
        running += changes[low]
        probe = 0. if low<0<=high else (low+high)/2
        if running>best or (running==best and chosen is not None and abs(probe)<abs(chosen)):
            best,chosen = running,probe
    if sum(r.hit(chosen) for r in ranges)!=best:
        raise ValueError("Signed interval sweep failed")
    return best,chosen


def choose(ranges):
    best = None
    for sign in (1,-1):
        hits,cut = best_threshold(ranges[sign])
        if best is None or hits>best[0]:
            best = hits,sign,cut
    return best


def exhaustive():
    rng = np.random.default_rng(191001)
    trials = 0
    for n in range(2,8):
        for _ in range(12):
            s = rng.integers(-4,5,n).astype(float)
            d = rng.integers(-3,4,n).astype(float)
            ids = eligible(s,2.)
            unique,group = np.unique(d,return_inverse=True)
            reached = {int((s+np.array(levels)[group]).argmax())
                       for levels in combinations_with_replacement((0.,1.,2.),len(unique))}
            for y in range(n):
                r = success_range(ids,d[ids],y)
                if r.reachable()!=(y in reached):
                    raise ValueError("Monotone enumeration differs from greedy reach")
                for t in (*unique,float(d.max()+1)):
                    if r.hit(t)!=int((s+2.*(d>=t)).argmax()==y):
                        raise ValueError("A strict or closed score boundary differs")
            trials+=1
    return trials


def main(args):
    start = perf_counter()
    tests = exhaustive()
    cap = read(args.capture)
    ref = np.load(args.metrics,allow_pickle=False)
    quant,branch = (json.loads(p.read_text()) for p in (args.quant,args.branch))
    for p in (args.metrics,args.capture):
        if quant["hashes"][str(p)]!=digest(p):
            raise ValueError("Changed quantized reference")
    cases = {n:[] for n in SOURCES}
    counts = []
    direct = 0
    seen = set()
    for j,(key,base,teacher,raw,t) in enumerate(vocab_rows(cap[1:-1],args.scratch,args.teachers)):
        ids = eligible(base,BOOST)
        target = int(teacher.argmax())
        if (key!=(ref["domain"][j],ref["document"][j],ref["position"][j])
                or ids[0]!=ref["q4_4__top"][j] or target!=ref["teacher_top"][j]):
            raise ValueError("Different candidate or prefix")
        counts.append(len(ids))
        perm = np.random.default_rng(191100+j).permutation(len(ids))
        for name in SOURCES:
            end = from_bits(raw[name][t])
            d = end[ids]-base[ids]
            values = d-d[0]
            wrong = values[perm]
            wrong = wrong-wrong[0]
            fit = {sign:success_range(ids,sign*values,target) for sign in (1,-1)}
            sham = any(success_range(ids,sign*wrong,target).reachable() for sign in (1,-1))
            if key[:2] not in seen:
                for sign in (1,-1):
                    direction = sign*((end-base)-(end[ids[0]]-base[ids[0]]))
                    for threshold in (0.,direction[target],direction[target]+.03125):
                        pred = int((base+BOOST*(direction>=threshold)).argmax())
                        if (pred!=emit_word(ids,sign*values,threshold) or fit[sign].hit(threshold)!=int(pred==target)):
                            raise ValueError("Full-vocabulary decision disagrees with interval")
                        direct+=1
            cases[name].append((ids,values,fit,sham))
        seen.add(key[:2])
    rows = {k:ref[k] for k in ("domain","document","position","target","teacher_top")}
    rows["base"] = ref["q4_4__top"]
    rows["eligible"] = np.array(counts)
    domains = {}
    for d in ("wiki_test","pg19"):
        mask = rows["domain"]==d
        n = int(mask.sum())
        fixed = [(quant["prices"][a],1-v["matches"]/n) for a,v in quant["domains"][d]["metrics"].items()
                 if a in quant["prices"] and "oracle" not in a and not a.startswith("ideal")]
        fixed += [(v["price"],1-v["matches"]/n) for v in branch["domains"][d]["matched"]["policies"].values()]
        fixed.sort()
        outcomes = {}
        base_hit = rows["base"][mask]==rows["teacher_top"][mask]
        for name,data in cases.items():
            def fit_partition(use):
                return choose({s:[data[j][2][s] for j in np.flatnonzero(use)] for s in (1,-1)})
            _,sign,threshold = fit_partition(~mask)
            held_best,_,_ = fit_partition(mask)
            reach = np.array([r[2][1].reachable() or r[2][-1].reachable() for r in data])
            shuffled = np.array([r[3] for r in data])
            preds = np.array([emit_word(ids,sign*direction,threshold) for ids,direction,_,_ in data])
            for j in np.flatnonzero(mask):
                if bool(data[j][2][sign].hit(threshold))!=(preds[j]==ref["teacher_top"][j]):
                    raise ValueError("Cross-domain action disagrees with interval")
            hits = preds[mask]==ref["teacher_top"][mask]
            for suffix,values in (("top",preds),("reachable",reach),("permuted",shuffled)):
                k = name+"__"+suffix
                if k not in rows:
                    rows[k] = np.empty(len(mask),dtype=values.dtype)
                rows[k][mask] = values[mask]
            price = quant["prices"][name]
            def ratio(h):
                return min_cost(1-h/n,fixed)/price
            outcomes[name] = dict(threshold_from_other=threshold,sign=sign,
                direct_endpoint_hits=quant["domains"][d]["metrics"][name]["matches"],
                actual_hits=int(hits.sum()), actual_text=int((preds[mask]==ref["target"][mask]).sum()),
                corrected=int((hits&~base_hit).sum()), regressed=int((~hits&base_hit).sum()),
                best_held_threshold=held_best, max_hits=int(reach[mask].sum()), permuted_max=int(shuffled[mask].sum()),
                price=price, actual_ratio=ratio(hits.sum()), oracle_ratio=ratio(reach[mask].sum()),
                required_hits=int(np.ceil(n*(1-affordable_kl(1.15*price,fixed))-1e-10)))
        domains[d] = dict(positions=n,base_hits=int(base_hit.sum()),
            eligible_count_quantiles=np.quantile(rows["eligible"][mask],[0,.5,.9,1]).tolist(),sources=outcomes)
    with args.rows.open("xb") as f:
        np.savez_compressed(f,**rows)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak>2**30 or args.rows.stat().st_size>3*2**20:
        raise MemoryError("Registered report limits exceeded")
    paths=(args.capture,args.metrics,args.quant,args.branch,args.protocol,args.rows,Path(__file__))
    print(json.dumps(dict(revision=quant["revision"],wiki_revision=quant["wiki_revision"],domains=domains,
        exact_small_cases=tests,direct_tests=direct,seconds=perf_counter()-start,peak_bytes=peak,
        hashes={str(p):digest(p) for p in paths}),indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","metrics","quant","branch","scratch","teachers","protocol","rows"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
