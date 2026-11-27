"""Price ordered candidate evidence against the exact random-record null at equal oracle privilege."""

import argparse
from itertools import permutations
import json
from math import comb
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from logit_direction import digest, read
from ordinal_greedy_lookahead import BOOST, eligible, success_range
from quantized_membership_report import SOURCES, vocab_rows
from source_additivity import min_cost
from sparse_score_bound import from_bits


def random_records(values,r):
    if r==0:
        return 0.,0.
    if r==1:
        return 1.,1.
    _,counts = np.unique(values,return_counts=True)
    n = len(values)
    total = n*comb(n-1,r-1)
    below,high,low = 0,0,0
    for count in counts:
        count = int(count)
        above = n-below-count
        if below>=r-1:
            high += count*comb(below,r-1)
        if above>=r-1:
            low += count*comb(above,r-1)
        below += count
    return high/total,(high+low)/total


def check():
    err = 0.
    for values in ((1,1,2),(0,0,1,2,2),(1,2,3,4,5)):
        items = list(permutations(values))
        for r in range(2,len(values)+1):
            high = sum(row[r-1]>max(row[:r-1]) for row in items)/len(items)
            low = sum(row[r-1]<min(row[:r-1]) for row in items)/len(items)
            a,b = random_records(values,r)
            err = max(err,abs(a-high),abs(b-(high+low)))
    if err>1e-12:
        raise ValueError("Random record identity failed exhaustive permutation")
    return err


def main(args):
    start=perf_counter()
    error=check()
    old,quant,branch = (json.loads(p.read_text()) for p in (args.previous,args.quant,args.branch))
    for p in (args.capture,args.metrics,args.previous_rows,args.quant,args.branch):
        if old["hashes"][str(p)]!=digest(p):
            raise ValueError("Changed ordered readout")
    ref = np.load(args.previous_rows,allow_pickle=False)
    entries = []
    for j,(key,base,teacher,raw,t) in enumerate(vocab_rows(read(args.capture)[1:-1],args.scratch,args.teachers)):
        if key!=(ref["domain"][j],ref["document"][j],ref["position"][j]):
            raise ValueError("Wrong prefix")
        ids = eligible(base,BOOST)
        y = int(teacher.argmax())
        loc = np.flatnonzero(ids==y)
        r = int(loc[0])+1 if len(loc) else 0
        row=dict(rank=r,hash_positive=(1/r if r else 0.),hash_both=(min(1.,2/r) if r else 0.))
        for name in SOURCES:
            v = from_bits(raw[name][t])[ids]-base[ids]
            pos=success_range(ids,v,y).reachable()
            both=pos or success_range(ids,-v,y).reachable()
            if bool(ref[name+"__reachable"][j])!=both:
                raise ValueError("Greedy reach differs")
            high,any_sign = random_records(v,r)
            row.update({name+"__positive":pos,name+"__both":both,name+"__random_positive":high,
                        name+"__random_both":any_sign})
        entries.append(row)
    rows={k:np.array([r[k] for r in entries]) for k in entries[0]}
    with args.rows.open("xb") as f:
        np.savez_compressed(f,**rows,**{k:ref[k] for k in ("domain","document","position")})
    domains={}
    for d in old["domains"]:
        m=ref["domain"]==d
        n=int(m.sum())
        orig=quant["domains"][d]["metrics"]
        fixed=[(quant["prices"][a],1-v["matches"]/n) for a,v in orig.items()
               if a in quant["prices"] and "oracle" not in a and not a.startswith("ideal")]
        fixed.extend((v["price"],1-v["matches"]/n) for v in branch["domains"][d]["matched"]["policies"].values())
        base=quant["prices"]["q4_4"]
        outcomes={}
        for name in SOURCES:
            for mode in ("positive","both"):
                actual=int(rows[name+"__"+mode][m].sum())
                sham=float(rows[name+"__random_"+mode][m].sum())
                free=float(rows["hash_"+mode][m].sum())
                menu=sorted(fixed+[(base,1-free/n)])
                outcomes[name+"__"+mode]=dict(actual=actual,tie_matched_random_expected=sham,
                    free_hash_expected=free,real_minus_sham=actual-sham,
                    equal_information_price_ratio=min_cost(1-actual/n,menu)/quant["prices"][name])
        domains[d]=dict(positions=n,outcomes=outcomes)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak>512*2**20 or args.rows.stat().st_size>2**20:
        raise MemoryError("Registered supplemental cap exceeded")
    paths=(args.previous,args.previous_rows,args.capture,args.metrics,args.quant,args.branch,args.protocol,
           args.rows,Path(__file__))
    print(json.dumps(dict(domains=domains,permutation_error=error,seconds=perf_counter()-start,peak_bytes=peak,
        hashes={str(p):digest(p) for p in paths}),indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("previous","previous_rows","capture","metrics","quant","branch",
                 "scratch","teachers","protocol","rows"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
