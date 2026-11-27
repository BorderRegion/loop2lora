"""Certify a first-token deadline upper bound on real burst completions, with a preemptive prefill relaxation."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from math import ceil, floor
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linprog


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def typical_ns(values):
    return median([Fraction(v) for v in values])


def deadlines(records, grant_missing=False):
    header = records[0]
    if records[-1]["kind"]!="complete" and not grant_missing:
        raise ValueError("only complete native calibration panels set deadlines")
    table = {}
    missing = []
    for depth, planned in zip(header["depths"], header["rows"], strict=True):
        for i, edge in enumerate(header["bins"]):
            expected = set(planned[3*i:3*i+3])
            rows = [r for r in records if r["kind"]=="request" and r["depth"]==depth and r["upper"]==edge]
            observed = {r["row"] for r in rows}
            if len(expected)!=3 or len(rows)!=len(observed) or not observed<=expected:
                raise ValueError(f"calibration rows differ from registration at {depth}/{edge}")
            if expected!=observed:
                if grant_missing:
                    missing.append(dict(depth=depth,upper=edge,missing_rows=sorted(expected-observed)))
                    continue
                raise ValueError(f"missing independent calibration requests at {depth}/{edge}")
            ttft = typical_ns([r["ttft_ns"] for r in rows])
            gaps = [typical_ns(r["itl_ns"]) for r in rows if r["itl_ns"]]
            itl = typical_ns(gaps) if gaps else None
            for label, factor in (("tight",Fraction(5,4)),("relaxed",2)):
                table[depth,edge,label] = dict(depth=depth,upper=edge,slo=label,ttft_ns=ceil(factor*ttft),
                      itl_ns=ceil(factor*itl) if itl is not None else None,
                      rows=[r["row"] for r in rows],requests_with_gaps=len(gaps))
    return table, missing


def shared_prefixes(rows, tokens, model):
    # A lexicographic neighbour attains the longest common prefix with any other entry.
    entries = sorted((tokens[str(r["row"])][model],r["row"]) for r in rows)
    shared = {row:0 for _,row in entries}
    for (a,ra),(b,rb) in zip(entries,entries[1:]):
        common=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        shared[ra]=max(shared[ra],common)
        shared[rb]=max(shared[rb],common)
    return shared


@dataclass(frozen=True)
class Job:
    row: int
    release: int
    deadline: int
    work: Fraction  # nanoseconds at device peak
    length: int
    shared: int
    depth: int


def constraints(jobs):
    # The tightest interval for a given contained set has endpoints among releases/deadlines.
    tight = {}
    for start in sorted({j.release for j in jobs}):
        for end in sorted({j.deadline for j in jobs}):
            if end <= start:
                continue
            inside = tuple(i for i,j in enumerate(jobs) if start<=j.release and j.deadline<=end)
            if inside and sum(jobs[i].work for i in inside)>end-start:
                span = end-start
                if inside not in tight or span<tight[inside][0]:
                    tight[inside]=(span,start,end)
    return [(start,end,inside) for inside,(_,start,end) in tight.items()]


def solve(jobs):
    rows = constraints(jobs)
    exact_dual = []
    if rows:
        matrix = np.zeros((len(rows),len(jobs)))
        for k,(_,_,inside) in enumerate(rows):
            for i in inside:
                matrix[k,i]=float(jobs[i].work/10**9)
        budget = [(end-start)/10**9 for start,end,_ in rows]
        result = linprog(-np.ones(len(jobs)),A_ub=matrix,b_ub=budget,bounds=(0,1),
                         method="highs",options={"time_limit":60})
        if not result.success:
            raise ValueError(f"prefill relaxation did not finish: {result.message}")
        for row, raw_price in zip(rows,-result.ineqlin.marginals,strict=True):
            if raw_price>1e-12:
                # Any nonnegative rational multiplier works. Complete the upper-bound
                # multipliers exactly, so a floating solver tolerance cannot tighten the bound.
                price = Fraction(float(raw_price)).limit_denominator(10**8)
                if price:
                    exact_dual.append((*row,price))
        primal = -result.fun
    else:
        primal = len(jobs)
    charges = [Fraction(0)]*len(jobs)
    upper = Fraction(0)
    for start,end,inside,price in exact_dual:
        upper += Fraction(end-start,10**9)*price
        for i in inside:
            charges[i] += jobs[i].work/10**9*price
    upper += sum(max(0,1-c) for c in charges)
    if upper+1e-7<primal:
        raise ValueError("dual value below the comparison primal")
    return dict(integral_upper=floor(upper),exact_dual_value=str(upper),relaxed_primal=primal,
                overloaded_intervals=len(rows),
                intervals=[dict(start_ns=a,end_ns=b,price_per_second=str(y)) for a,b,_,y in exact_dual])


def small_check(jobs):
    # Independently test every subset by actually running earliest-deadline-first
    # preemptive service. This also catches a reversed containment inequality.
    sample = jobs[:8]
    best = 0
    for mask in range(1<<len(sample)):
        if mask.bit_count()<=best:
            continue
        pending = sorted((j.release,j.deadline,j.work) for i,j in enumerate(sample) if mask>>i&1)
        active = []
        now = Fraction(0)
        while pending or active:
            if not active:
                now=max(now,pending[0][0])
            while pending and pending[0][0]<=now:
                _,due,work=pending.pop(0)
                active.append((due,work))
            active.sort(reverse=True)
            due,work=active.pop()
            run=min(work,pending[0][0]-now) if pending else work
            now+=run
            if now>due:
                break
            if run<work:
                active.append((due,work-run))
        else:
            best=mask.bit_count()
    upper=solve(sample)["integral_upper"]
    if best>upper:
        raise ValueError("relaxation excluded a preemptively feasible subset")
    return dict(jobs=len(sample),enumerated_feasible_best=best,upper=upper)


def main(args):
    manifest_raw=args.manifest.read_bytes()
    manifest=json.loads(manifest_raw)
    inputs_raw=args.tokens.read_bytes()
    if sha(inputs_raw)!=manifest["token_cache_sha256"]:
        raise ValueError("unexpected token cache for prefix reuse")
    inputs=json.loads(inputs_raw)
    capacity_raw=args.capacity.read_bytes()
    capacity=json.loads(capacity_raw)
    all_rows=manifest["requests"]
    data=[]
    for path in args.native:
        raw=path.read_bytes()
        src=[json.loads(s) for s in raw.splitlines()]
        if src[0]["manifest_sha256"]!=sha(manifest_raw):
            raise ValueError("calibration for different inputs")
        model=src[0]["model"]
        table, missing=deadlines(src,args.grant_missing)
        shared=shared_prefixes(all_rows,inputs,model)
        flop={r["depth"]:r["core_only_flop_floor_per_position"] for r in capacity["models"][model]}
        windows=[]
        for quarter in range(4):
            for scale in (1,20):
                jobs=[]
                unpriced=[]
                for r in (x for x in all_rows if x["quarter"]==quarter):
                    rid=r["row"]
                    length=r["models"][model]["tokens"]
                    depth=r[model+"_depth"]
                    edge=next(e for e in src[0]["bins"] if length<=e)
                    if (depth,edge,r["slo"]) not in table:
                        unpriced.append(rid)
                        continue
                    release=r["arrival_100ns"]*100*scale
                    deadline=release+table[depth,edge,r["slo"]]["ttft_ns"]
                    # Drop the full last recurrence, every shared-prefix token,
                    # and all output, attention, non-Core, and memory costs.
                    work=Fraction((length-shared[rid])*(depth-1)*flop[depth],
                                  depth*capacity["peak_bf16_tflops"]*1000)
                    jobs.append(Job(rid,release,deadline,work,length,shared[rid],depth))
                bound=solve(jobs)
                if unpriced:
                    # Each omitted job gets a full success without consuming any resource.
                    bound["integral_upper"]+=len(unpriced)
                    bound["exact_dual_value"]=str(Fraction(bound["exact_dual_value"])+len(unpriced))
                    bound["relaxed_primal"]+=len(unpriced)
                n=bound["integral_upper"]
                windows.append(dict(quarter=quarter,time_scale=scale,split="development" if quarter<2 else "holdout",
                                    **bound,checks=small_check(jobs),
                                    **({"unpriced_rows_granted_full_success":unpriced} if unpriced else {}),
                                    paid_successes_sufficient_for_at_most_1p05=ceil(Fraction(100*n,105)),
                                    jobs=[dict(row=j.row,ready_ns=j.release,ttft_due_ns=j.deadline,
                                               min_work_ns=str(j.work),depth=j.depth,length=j.length,
                                               free_prefix=j.shared) for j in jobs]))
        data.append(dict(model=model,source=path.name,source_sha256=sha(raw),
                         **({"unpriced_calibration_cells":missing} if missing else {}),
                         deadline_table=list(table.values()),windows=windows))
    with args.output.open("x") as out:
        json.dump(dict(manifest_sha256=sha(manifest_raw),capacity_sha256=sha(capacity_raw),
                       scope="mandatory dense projections in first R-1 visits only at rated BF16 peak; "
                             "free longest common token prefix with any request in all four windows, "
                             "no external precomputed prompt cache, free full decode and arbitrary preemption",
                       units="nanoseconds; multiplier prices per second; residual unit upper multipliers "
                             "max(0,1-sum of interval charges) exactly reconstructed",
                       panels=data),out,allow_nan=False,separators=(",",":"))
        out.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("manifest","tokens","capacity","output"):
        parser.add_argument(field,type=Path)
    parser.add_argument("native",type=Path,nargs="+")
    parser.add_argument("--grant-missing",action="store_true",
                        help="optimistically grant every request in an incomplete calibration cell a free success")
    main(parser.parse_args())
