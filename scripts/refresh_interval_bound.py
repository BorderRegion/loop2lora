"""Enumerate exact-support execution plans and price their extra padded causal pairs on CPU."""

import argparse
from itertools import groupby, product
import json
from pathlib import Path


def runs(blocks, block):
    result=[]
    for _,group in groupby(enumerate(blocks),key=lambda v:v[1]-v[0]):
        b=[x for _,x in group]
        result.append((b[0]*block,(b[-1]+1)*block))
    return result


def pairs(ranges):
    start=ranges[0][0]
    width=ranges[-1][1]-start
    active=sum(b-a for a,b in ranges)
    return active*start+width*(width+1)//2


def price(plan,pair_s,segment_s):
    return pair_s*sum(pairs(group) for group in plan)+segment_s*len(plan)


def fixed(rs,gap):
    result=[]
    for r in rs:
        if result and r[0]-result[-1][-1][1]<=gap:
            result[-1].append(r)
        else:
            result.append([r])
    return result


def greedy(rs,pair_s,segment_s):
    groups=[[r] for r in rs]
    while len(groups)>1:
        costs=[pair_s*(pairs(a+b)-pairs(a)-pairs(b))-segment_s for a,b in zip(groups,groups[1:])]
        idx=min(range(len(costs)),key=costs.__getitem__)
        if costs[idx]>=0:
            break
        groups[idx:idx+2]=[groups[idx]+groups[idx+1]]
    return groups


def optimum(rs,pair_s,segment_s):
    values,parents=[0.],[-1]
    for j in range(1,len(rs)+1):
        value,i=min((values[i]+pair_s*pairs(rs[i:j])+segment_s,i) for i in range(j))
        values.append(value)
        parents.append(i)
    j=len(rs)
    out=[]
    while j:
        out.append(rs[parents[j]:j])
        j=parents[j]
    return out[::-1]


def check():
    rs=[(0,2),(3,7),(10,12),(20,21),(24,28)]
    for unit in (.005,.03):
        for overhead in (.5,2.,8.):
            costs=[]
            for splits in product((False,True),repeat=len(rs)-1):
                groups=[[rs[0]]]
                for separate,r in zip(splits,rs[1:],strict=True):
                    if separate:
                        groups.append([])
                    groups[-1].append(r)
                costs.append(price(groups,unit,overhead))
            opt=optimum(rs,unit,overhead)
            assert abs(price(opt,unit,overhead)-min(costs))<1e-8
            for group in opt:
                s,w=group[0][0],group[-1][1]-group[0][0]
                active={i for a,b in group for i in range(a,b)}
                explicit=sum(i+1 for i in active)+sum(j+1 for j in range(w) if j+s not in active)
                assert pairs(group)==explicit


def report(ranking,geometry,requests):
    check()
    rows=list(map(json.loads,ranking.read_text().splitlines()))
    g=json.loads(geometry.read_text())
    v=json.loads(requests.read_text())
    if not (rows[0]["revision"]==g["revision"]==v["revision"]):
        raise ValueError("different model")
    n=rows[0]["prefix"]
    block=rows[0]["block"]
    names={r["i"]:r["name"] for r in rows if r["kind"]=="document"}
    keys={names[r["i"]]:r["indices"] for r in rows if r["kind"]=="ranking"}
    unit=g["third_aggregation_s"]/(n*(n+1)/2)
    first=names[0]
    arms=v["books"][first]["arms"]
    p_m,p_r=(sum(pairs([x]) for x in runs(keys[first][a],block)) for a in ("mass","recent"))
    overhead=(arms["mass"]["sparse_stage_s"]-arms["recent"]["sparse_stage_s"]-unit*(p_m-p_r))/(arms["mass"]["runs"]-arms["recent"]["runs"])
    if overhead<=0:
        raise ValueError("no positive fragmentation cost to eliminate")
    books={}
    for name in names.values():
        book=v["books"][name]
        mass=book["arms"]["mass"]
        rs=runs(keys[name]["mass"],block)
        if len(rs)!=mass["runs"]:
            raise ValueError("different active layout")
        prices={}
        for label,rate in (("measured",overhead),("half",overhead/2)):
            policies={"separate":[[r] for r in rs],"all":[rs],**{f"gap{k}":fixed(rs,k) for k in (64,256,512)},
                      "greedy":greedy(rs,unit,rate),"optimum":optimum(rs,unit,rate)}
            base=price(policies["separate"],unit,rate)
            data={}
            for method,plan in policies.items():
                total=mass["total_s"]-base+price(plan,unit,rate)
                data[method]=dict(groups=len(plan),spans=[[group[0][0],group[-1][1]] for group in plan],
                                  pairs=sum(pairs(group) for group in plan),model_total_s=total,
                                  speed_vs_current=mass["total_s"]/total,meets_deadline=total<=book["request_deadline_s"])
            data["greedy_relative_to_optimum"]=data["greedy"]["model_total_s"]/data["optimum"]["model_total_s"]
            prices[label]=data
        books[name]=dict(deadline_s=book["request_deadline_s"],cases=prices)
    proceed=all(b["cases"]["measured"]["optimum"]["meets_deadline"] and
                b["cases"]["measured"]["optimum"]["speed_vs_current"]>=1.05 for b in books.values())
    return dict(revision=g["revision"],pair_cost_s=unit,overhead_per_run_s=overhead,
                price_source=first,books=books,passes_model_gate=proceed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ranking","geometry","requests"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
