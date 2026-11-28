"""Construct ordinary native batches, retaining canonical histories or loading them by deadline."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest
from elastic_history_pressure import CAP, catalogue, cohorts, pair, read, write


def sharing(manifest,token_path):
    assert digest(token_path)==manifest["token_cache_sha256"]
    from hashlib import sha256
    import struct
    raw=read(token_path)
    out={}
    for family in ("huginn","ouro"):
        by={r["row"]:raw[str(r["row"])][family] for r in manifest["requests"]}
        meta={r["row"]:r["models"][family] for r in manifest["requests"]}
        for r,words in by.items():
            assert len(words)==meta[r]["tokens"] and sha256(struct.pack(f"<{len(words)}I",*words)).hexdigest()==meta[r]["sha256"]
        # Only shared trie nodes can reduce physical storage. Record their
        # memberships and multiplicities without publishing any prompt text.
        level=[tuple(by)]
        nodes=Counter()
        depth=0
        while level:
            following=[]
            for ids in level:
                children=defaultdict(list)
                for r in ids:
                    if depth<len(by[r]):
                        children[by[r][depth]].append(r)
                for who in children.values():
                    if len(who)>1:
                        group=tuple(sorted(who))
                        nodes[group]+=1
                        following.append(group)
            level=following
            depth+=1
        out[family]=[[n,list(g)] for g,n in sorted(nodes.items())]
    return out


def saved(by,nodes):
    result=0
    for count,ids in nodes:
        row_sizes=[by[r].kv for r in ids if r in by]
        result+=count*(sum(row_sizes)-max(row_sizes,default=0))
    return result


@cache
def stage_cost(model,depth,length,stage,count):
    if not count:
        return 0,[]
    rows=[v for v in catalogue() if v["exact"] and (v["model"],v["depth"],v["length"],v["stage"])==(model,depth,length,stage)]
    if not rows:
        raise ValueError((model,depth,length,stage))
    # Use real physical buckets, permit padding and split. One row in this
    # calculation corresponds to one distinct native history.
    choices=[]
    for v in rows:
        used=min(count,v["width"])
        cost,tail=stage_cost(model,depth,length,stage,count-used)
        choices.append((cost+v["ns"],[dict(use=used,price=v)]+tail))
    return min(choices,key=lambda o:o[0])


def one_group(model,d,length,n):
    stages=("prelude","core","coda") if model=="huginn" else ("core","head")
    priced={s:stage_cost(model,d,length,s,n) for s in stages}
    duration=sum(t*(d if s=="core" else 1) for s,(t,_) in priced.items())
    return duration,priced


def ordinary(model,rows,credit,metric):
    cells=defaultdict(list)
    skipped=[]
    for r in rows:
        live=r.tokens+r.credit(credit)
        length=next((v for v in (128,512,2048) if v>=live),None)
        if length is None or r.itl is None:
            skipped.append(r.row)
            continue
        cells[r.due(credit),r.depth,length].append(r)
    # Dynamic programming over deadline classes. The sorted Pareto frontier
    # retains a higher score at a higher finish time only when necessary.
    states={0:(0,())}
    all_groups=[]
    for key,clients in sorted(cells.items()):
        due,d,length=key
        clients.sort(key=lambda r:(-r.history(credit),r.row))
        groups=[(0,0,())]
        for n in range(1,len(clients)+1):
            chosen=clients[:n]
            duration,_=one_group(model,d,length,n)
            gain=n if metric=="count" else sum(r.history(credit) for r in chosen)
            groups.append((duration,gain,tuple(r.row for r in chosen)))
        all_groups.append((key,groups))
        options={}
        for t,(score,plans) in states.items():
            for k,(cost,gain,_) in enumerate(groups):
                finish=t+cost
                if finish<=due and score+gain>options.get(finish,(-1,()))[0]:
                    options[finish]=(score+gain,plans+(k,))
        states={}
        best=-1
        for t,record in sorted(options.items()):
            if record[0]>best:
                best=record[0]
                states[t]=record
    end,(score,plans)=max(states.items(),key=lambda p:p[1][0])
    actions=[]
    clock=0
    for ((due,d,length),choices),k in zip(all_groups,plans,strict=True):
        if k:
            cost,_,ids=choices[k]
            clock+=cost
            assert clock<=due
            actions.append(dict(rows=ids,due=due,depth=d,length=length,finish=clock,charge=cost))
    assert clock==end
    return dict(score=score,actions=actions,unpriced=skipped)


def swapping(plan,by,credit,room,extra):
    selected=[r for a in plan for r in a["rows"]]
    writes=sum(by[r].kv for r in selected)
    capacity=room-extra-writes
    assert capacity>0
    raw=[sum(by[r].history(credit) for r in a["rows"]) for a in plan]
    if max(raw,default=0)>capacity:
        return dict(group_too_large=True,workspace=extra,largest_group=max(raw),available=capacity)
    # Initially pin earlier batches, give all existing host backing for free.
    # On completing a batch its old pages can be discarded. New KV of every
    # stream is kept. The next batch fits in full before native attention begins.
    hot=capacity
    total=0
    bandwidth=Fraction(0)
    limiting=None
    transfers=[]
    for i,(group,volume) in enumerate(zip(plan,raw,strict=True)):
        ready=min(hot,volume)
        hot-=ready
        total+=volume-ready
        slack=group["due"]-group["finish"]
        if total:
            if slack==0:
                return dict(workspace=extra,zero_slack=True,bytes_due=total,limiting_group=i)
            required=Fraction(total*10**9,slack)
            if required>bandwidth:
                bandwidth,limiting=required,i
        transfers.append(volume-ready)
    assert total==max(0,sum(raw)-capacity)
    return dict(workspace=extra,kept_new_kv=writes,available=capacity,transfer_bytes=total,
                bytes_by_batch=transfers,required_bytes_per_s=pair(bandwidth),limiting_group=limiting)


def main(output,topology,releases):
    nodes=read(topology)
    cap=read(CAP)
    published=read(releases)
    data={}
    for name,rows in cohorts().items():
        model=name.split("/")[0]
        by={r.row:r for r in rows if r.budget>=2}
        weight=cap["models"][model][0]["bf16_known_resident_weight_bytes"]
        bf16_weights=2*published[model]["safetensors"]["total"]
        assert bf16_weights>=weight
        room=cap["memory_cap_bytes"]-bf16_weights
        data[name]={}
        for credit in (0,1,3):
            for goal in ("count","history"):
                result=ordinary(model,by.values(),credit,goal)
                plan=result["actions"]
                active={r:by[r] for a in plan for r in a["rows"]}
                # Base prompt only for the compulsory footprint after granting
                # all prefix sharing, including across incompatible seed paths.
                kv=sum(r.history(credit) for r in active.values())
                minimum=sum(r.history(0) for r in active.values())-saved(active,nodes[model])
                result.update(count=len(active),kv=kv,prompt_shared_floor=minimum,charged_weight_bytes=bf16_weights,
                              swap=[swapping(plan,by,credit,room,x*2**30) for x in (0,4)])
                data[name][f"{credit}/{goal}"]=result
    pricing={}
    for model,depth,length,stage,n in sorted({(name.split("/")[0],a["depth"],a["length"],s,len(a["rows"]))
        for name,variants in data.items() for result in variants.values() for a in result["actions"]
        for s in (("prelude","core","coda") if name.startswith("huginn") else ("core","head"))}):
        cost,parts=stage_cost(model,depth,length,stage,n)
        pricing[f"{model}/{depth}/{length}/{stage}/{n}"]=dict(ns=cost,parts=parts)
    write(output,dict(cohorts=data,stage_prices=pricing))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("topology","calendars"))
    cli.add_argument("input",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--releases",type=Path,default=Path("evidence/232/releases.json"))
    args=cli.parse_args()
    if args.mode=="topology":
        write(args.output,sharing(read(MANIFEST),args.input))
    else:
        main(args.output,args.input,args.releases)
