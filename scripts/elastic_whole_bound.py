"""Interval certificates for whole arrivals under free future inputs or a paid common block drafter."""
import argparse
from fractions import Fraction
from itertools import combinations
import json
from math import floor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from elastic_flood_service import PACKET, matched
from elastic_whole_inputs import data, full_window, outcome, prices


PPM = 10**6
SCALE = 10**8


def private_prefix(o, n, ref, tape, core, draft, mode):
    if mode == "given":
        unit = min(core[w]//w for w in range(1, PACKET+1))
        return [j*o.depth*unit for j in range(n)]
    best = [0]+[10**21]*(n-1)
    for i in range(n-1):
        limit = min(PACKET, n-1-i)
        if tape is not None:
            limit = min(limit, 1+matched(tape[i][0], ref["words"][i+1:]))
        for k in range(1, limit+1):
            value = best[i] + o.depth*core[k] + (draft[1] if k>1 else 0)
            best[i+k] = min(best[i+k], value)
    assert all(0 <= y-x <= o.gap for x,y in zip(best, best[1:]))
    return best


def concurrency(core, draft, mode, max_clients):
    limit = len(core)-1
    unit = min(core[w]//w for w in range(1, PACKET+1))
    # For v verifier clients sharing w positions, maximize private one-client charges.
    values = [{0:0}]
    for v in range(1, min(max_clients, limit)+1):
        result = {}
        for total, value in values[-1].items():
            for k in range(1, min(PACKET, limit-total)+1):
                result[total+k] = max(result.get(total+k, 0), value+core[k])
        values.append(result)
    ratios = [PPM]*(max_clients+1)
    for d in range(min(limit//PACKET,max_clients)+1):
        for v, table in enumerate(values):
            if d+v == 0 or d+v > max_clients or (d and v and mode == "split") or (d and mode == "critical"):
                continue
            for w, summed in table.items():
                if d*PACKET+w > limit:
                    continue
                if mode == "given":
                    if d:
                        continue
                    credit, duration = w*unit, core[w]
                else:
                    credit, duration = d*draft[1]+summed, max(draft[d], core[w])
                value = (PPM*credit+duration-1)//duration
                ratios[d+v] = max(ratios[d+v], value)
    return list(np.maximum.accumulate(ratios).astype(int))


def endpoints(offers, sizes, pref):
    starts, ends = set(), set()
    for o in offers:
        n = sizes[o.row]
        marks = {o.release, o.first_due, o.release+pref[o.row], o.first_due+(n-1)*o.gap}
        starts.update(marks)
        ends.update(marks)
        ends.update(o.first_due+j*o.gap for j in {1,2,4,8,16,31,(n-1)//2} if j < n)
    return np.asarray([(a,b) for a in sorted(starts) for b in sorted(ends) if a<b], dtype=np.int64).T


def interval_work(offers, pref, prefixes, starts, ends):
    prompt = np.zeros((len(ends), len(offers)), dtype=np.int64)
    decode = np.zeros_like(prompt)
    for i,o in enumerate(offers):
        pre = pref[o.row]
        s = np.asarray(prefixes[o.row], dtype=np.int64)
        j = np.clip((ends-o.first_due)//o.gap, 0, len(s)-1)
        nxt = np.minimum(j+1, len(s)-1)
        # Deadline increments dominate all isolated private prefix cost increments.
        # For any future word, at most one private ns per wall ns can be outside I.
        need = np.maximum(s[j]-np.maximum(0, o.first_due+j*o.gap-ends),
                          s[nxt]-np.maximum(0, o.first_due+nxt*o.gap-ends))
        decode[:,i] = np.maximum(0, need - np.maximum(0, starts-o.release-pre))
        prompt[:,i] = np.maximum(0, pre-np.maximum(0, starts-o.release)-np.maximum(0, o.first_due-ends))
    return prompt,decode


def matrix(offers, sizes, pref, prefixes, ratios, starts, ends):
    available = np.zeros(len(starts), dtype=int)
    for o in offers:
        last = o.first_due+(sizes[o.row]-1)*o.gap
        available += (sizes[o.row]>1) & (o.release+pref[o.row] < ends) & (starts < last)
    stretch = np.array(ratios)[available]
    prompt,decode=interval_work(offers,pref,prefixes,starts,ends)
    return prompt+decode*PPM//stretch[:,None]


def simultaneous_prefills(a,b,pref):
    def fits(x,y):
        finish = x.release + pref[x.row]
        return finish <= x.first_due and max(finish,y.release)+pref[y.row] <= y.first_due
    return fits(a,b) or fits(b,a)


def make_constraints(offers, sizes, pref, refs, tapes, core, draft, mode):
    starts,ends = endpoints(offers,sizes,pref)
    matrices, limits, names = [], [], []
    price_tables = {}
    for tariff in (["given"] if mode == "given" else ["given",mode]):
        prefix = {o.row:private_prefix(o,sizes[o.row],refs.get(o.row),tapes.get(o.row),core,draft,tariff)
                  for o in offers}
        rates = concurrency(core, draft, tariff, len(offers))
        A = matrix(offers,sizes,pref,prefix,rates,starts,ends)
        overloaded = np.flatnonzero(A.sum(axis=1) > ends-starts)
        matrices.append(A[overloaded])
        limits.append((ends-starts)[overloaded])
        names.extend([tariff,int(starts[j]),int(ends[j])] for j in overloaded)
        price_tables[tariff] = list(map(int,rates))
    small, rhs = [], []
    for i,o in enumerate(offers):
        if o.release+pref[o.row] > o.first_due:
            x = [0]*len(offers)
            x[i] = 1
            small.append(x)
            rhs.append(0)
            names.append(["solo",o.row])
    for i,j in combinations(range(len(offers)),2):
        o,v = offers[i],offers[j]
        if o.release+pref[o.row] > o.first_due or v.release+pref[v.row] > v.first_due:
            continue
        if not simultaneous_prefills(o,v,pref):
            x = [0]*len(offers)
            x[i]=x[j]=1
            small.append(x)
            rhs.append(1)
            names.append(["prefill_pair",o.row,v.row])
    if small:
        matrices.append(np.asarray(small, dtype=np.int64))
        limits.append(np.asarray(rhs, dtype=np.int64))
    return np.vstack(matrices), np.concatenate(limits), names, price_tables


def pack(offers,A,b,names,separator=None):
    n=len(offers)
    normal=A / np.maximum(b,1)[:,None]
    bounds=np.minimum(b,1)
    selected={i for i,k in enumerate(names) if k[0] in ("solo","prefill_pair","prefill_set")}
    covers={}
    for iteration in range(70):
        ids=sorted(selected)
        inequalities=[normal[i] for i in ids]
        rhs=[bounds[i] for i in ids]
        for members in covers:
            line=np.zeros(n)
            line[list(members)]=1
            inequalities.append(line)
            rhs.append(len(members)-1)
        lp=linprog(-np.ones(n), A_ub=np.array(inequalities) if inequalities else None,
                   b_ub=rhs if rhs else None, bounds=(0,1), method="highs-ds",
                   options={"time_limit":40})
        if not lp.success:
            raise ValueError(lp.message)
        x=lp.x
        violations=normal@x-bounds
        worst=np.argsort(violations)[::-1][:12]
        new={int(i) for i in worst if violations[i]>1e-7 and i not in selected}
        if new:
            selected.update(new)
            continue
        if separator is not None and iteration<55:
            extra=separator(x)
            if extra:
                rows,limits,kinds=zip(*extra)
                selected.update(range(len(b),len(b)+len(extra)))
                A=np.vstack((A,rows))
                b=np.concatenate((b,limits))
                normal=np.vstack((normal,np.asarray(rows)/np.asarray(limits)[:,None]))
                bounds=np.concatenate((bounds,np.ones(len(extra))))
                names=names+list(kinds)
                continue
        # Any overweight subset is a valid integer cover. Propose covers near the fractional solution.
        before=len(covers)
        for i in np.argsort(violations)[::-1][:90]:
            if b[i]<=1:
                continue
            order=np.argsort(-normal[i]/np.maximum(1e-5,1-x))
            group=[]
            summed=0
            for j in order:
                if not A[i,j] or x[j]<=1e-7:
                    continue
                group.append(int(j))
                summed+=int(A[i,j])
                if summed>int(b[i]):
                    break
            if summed<=int(b[i]):
                continue
            for j in sorted(group,key=lambda j:x[j]):
                if summed-int(A[i,j])>int(b[i]):
                    group.remove(j)
                    summed-=int(A[i,j])
            key=tuple(sorted(group))
            if sum(x[j] for j in key)>len(key)-1+1e-7:
                covers.setdefault(key,int(i))
        if len(covers)==before or iteration>=42:
            break
    # The last actually solved relaxation is sufficient, even when further cuts exist.
    weights=[round(-v*SCALE) for v in lp.ineqlin.marginals]
    assert min(weights,default=0)>=0
    used=[]
    credit=[Fraction(0)]*n
    total=Fraction(0)
    for index,y in enumerate(weights):
        if not y:
            continue
        if index<len(ids):
            i=ids[index]
            den=max(1,int(b[i]))
            coeff=[Fraction(int(v),den) for v in A[i]]
            lim=Fraction(int(b[i]),den)
            used.append(dict(y=y,kind=names[i]))
        else:
            members=list(covers)[index-len(ids)]
            i=covers[members]
            assert sum(int(A[i,j]) for j in members)>int(b[i])
            coeff=[int(j in members) for j in range(n)]
            lim=len(members)-1
            used.append(dict(y=y,kind=names[i],cover=[offers[j].row for j in members]))
        total+=lim*y
        for j,v in enumerate(coeff):
            credit[j]+=v*y
    upper=(total+sum(max(0,SCALE-v) for v in credit))/SCALE
    return dict(upper=floor(upper),exact=str(upper),scale=SCALE,dual=used,lp=-lp.fun,
                offered=len(offers),interval_or_pair_constraints=len(b),generated_covers=len(covers))


def main(output):
    refs,tapes,core,_,profiles,observed,sources=data()
    result={}
    memo={}
    for q in (2,3):
        for s in (1,20):
            fs=full_window(q,s)
            for mask,os in (("all",fs),("known",[o for o in fs if o.row in tapes])):
                for price in ("dev","paid"):
                    pref=prices(os,observed,price)
                    for world in (("earliest","cap") if mask=="all" else ("cap",)):
                        sizes={o.row:outcome(o,refs,world) for o in os}
                        for mode in ("given","mix","split"):
                            A,b,kind,rates=make_constraints(os,sizes,pref,refs,tapes,core,profiles["fastest"],mode)
                            record=pack(os,A,b,kind)
                            key=f"q{q}/x{s}/{mask}/{price}/{world}/{mode}"
                            result[key]=record|dict(rows=[o.row for o in os],lengths=list(sizes.values()))
                            memo.update({m+"/"+str(len(os)):v for m,v in rates.items()})
    with output.open("x") as f:
        json.dump(dict(panels=result,sources=sources,private_rate_ppm=memo,
                       scope="Conditional on whole exclusive prefill tariffs and the native width menu. Given grants "
                             "all true future inputs and free readouts, up to 13 positions per client. Mix/split grant "
                             "first-error and purchase foreknowledge, complete published masks, free readouts, and "
                             "perfect proposals on clients lacking an archived tape. No handback before final client deadline."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
