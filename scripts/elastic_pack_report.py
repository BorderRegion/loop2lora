"""Independently replay row-packed service decisions and price the observed work on frozen stage menus."""

import argparse
from functools import cache
import hashlib
import json
from math import ceil
from pathlib import Path

from elastic_copy_frontier import block_draft
from elastic_stage_bound import prices


def replay(arm, refs, prompts, setup, *, controls=None, frontiers=None):
    depth, limit = setup["depth"], setup["limit"]
    lanes = [dict(words=r["words"][:1], inputs=[], levels=[], preds=[], head=0) for r in refs]
    paid = [0]*depth
    dropped = [0]*depth
    rejected_by = [[0]*depth for _ in range(depth)]
    # (distinct histories, positions, actually used readouts)
    charges = []
    gathered = calls = 0
    for tick_index, tick in enumerate(arm["ticks"]):
        active = [s for s,l in enumerate(lanes) if l["words"][-1] not in refs[s]["eos"] and len(l["words"])<limit]
        issued = []
        for s in active:
            l = lanes[s]
            live = len(l["inputs"]) > l["head"]
            seed = l["preds"][-1] if live else l["words"][-1]
            room = limit-1-len(l["inputs"])
            width = setup["max_shallow_width"]
            if arm["policy"] == "cdb":
                width = 0 if live else 1
            new = []
            if width and room and seed is not None and seed not in refs[s]["eos"]:
                history = prompts[s] + l["words"][:-1] + l["inputs"][l["head"]:] + [seed]
                new = [seed,*block_draft(history,room,width-1,set(refs[s]["eos"]))]
            l["inputs"].extend(new)
            l["levels"].extend([0]*len(new))
            l["preds"].extend([None]*len(new))
            issued.append(len(new))
        first_deep = sum(l["levels"].count(1) for l in lanes)
        if frontiers is not None:
            frontiers.append(dict(active=active, starts=issued, length=max(len(prompts[s])+len(lanes[s]["inputs"]) for s in active),
                                  ready=[[lanes[s]["levels"][lanes[s]["head"]:].count(v) for v in range(depth)]
                                         for s in active]))
        cap = setup["max_deep_width"]
        if controls is None:
            admit = arm["policy"]!="blocks2" or first_deep>=2*len(active) or not any(issued)
        else:
            view = controls[tick_index]
            if view["backlog"] != [lanes[s]["levels"].count(1) for s in active]:
                raise ValueError("first deep backlog disagrees with live tokens")
            admit, cap = view["admit"], view["deep_width"]
        expected = []
        for s in active:
            l = lanes[s]
            for v in range(depth):
                if v == 1 and not admit:
                    continue
                ready = [i for i in range(l["head"],len(l["inputs"])) if l["levels"][i]==v]
                expected.extend([s,v,i] for i in ready[:cap if v else setup["max_shallow_width"]])
        if (issued,first_deep,admit,expected)!=(tick["starts"],tick["first_deep_backlog"],
                                                tick["first_deep_admitted"],tick["rows"]):
            raise ValueError("dispatched cells disagree with causally available hypotheses")
        split = 0
        for width in tick["physical_widths"]:
            chunk = expected[split:split+width]
            owners = {}
            for s,v,i in chunk:
                owners.setdefault((s,v),[]).append(i)
            by_width = {}
            for (s,_),positions in owners.items():
                if positions!=list(range(positions[0],positions[-1]+1)):
                    raise ValueError("noncontiguous shared KV read")
                span = len(prompts[s])+positions[-1]+1
                by_width.setdefault(len(positions), []).append(span)
            if arm["layout"] == "width_groups":
                gathered += sum(len(spans)*max(spans) for spans in by_width.values())
                calls += len(by_width)
            else:
                gathered += sum(sum(spans) for spans in by_width.values())
                calls += len(owners) if arm["layout"] in ("causal_block","separate_groups") else width
            split += width
        if split != len(expected):
            raise ValueError("physical dispatch widths lost positions")
        for s,v,i in expected:
            l=lanes[s]
            if any(n<=v for n in l["levels"][:i]):
                raise ValueError("read of an unfinished earlier KV position")
            l["levels"][i] += 1
            paid[v] += 1
        decisions=iter(tick["readouts"])
        lost=[0]*depth
        for s,v,i in sorted(expected,key=lambda row:(row[0],row[2])):
            l=lanes[s]
            if i>=len(l["inputs"]) or (arm["policy"]=="cdb" and v!=depth-1):
                continue
            ds,dv,di,word,rejection=next(decisions)
            reject = i+1<len(l["inputs"]) and l["inputs"][i+1]!=word
            if (ds,dv,di,rejection)!=(s,v,i,reject):
                raise ValueError("readout modified a different version")
            if reject:
                for visits in l["levels"][i+1:]:
                    for d in range(visits):
                        lost[d]+=1
                        rejected_by[v][d]+=1
                for field in ("levels","inputs","preds"):
                    del l[field][i+1:]
            l["preds"][i]=word
            if v==depth-1:
                if l["head"]!=i or l["inputs"][i]!=l["words"][-1]:
                    raise ValueError("commit used an unverified input")
                l["words"].append(word)
                l["head"]+=1
        if next(decisions,None) is not None or lost!=tick["discarded_visits"]:
            raise ValueError("unexplained readout or discarded work")
        dropped=[a+b for a,b in zip(dropped,lost,strict=True)]
        charges.append((len({(s,v) for s,v,_ in expected}),len(expected),len(tick["readouts"])))
    gaps=[]
    for lane,client,ref in zip(lanes,arm["clients"],refs,strict=True):
        if lane["words"]!=client["words"] or lane["words"]!=ref["words"] or client["row"]!=ref["row"]:
            raise ValueError("client continuation changed")
        times=client["deliveries_ns"]
        if len(times)!=len(client["words"])-1 or times!=sorted(times):
            raise ValueError("invalid client clock")
        gaps.extend(y-x for x,y in zip([0]+times,times))
    n=sum(len(l["words"])-1 for l in lanes)
    if any(work-waste!=n for work,waste in zip(paid,dropped,strict=True)):
        raise ValueError("some issued positions never committed or rolled back")
    if any(sum(row[d] for row in rejected_by)!=dropped[d] for d in range(depth)):
        raise ValueError("rollback origin counts disagree")
    gaps.sort()
    return dict(policy=arm["policy"],layout=arm["layout"],commits=n,paid_by_visit=paid,dropped_by_visit=dropped,
                rejected_work_by_screening_visit_then_paid_visit=rejected_by,
                visit_count_ratio_if_all_post_shallow_waste_removed=sum(paid)/(sum(paid)-sum(dropped[1:])),
                readouts=sum(row[2] for row in charges),passes=len(charges),elapsed_ns=arm["elapsed_ns"],
                tokens_per_s=n*1e9/arm["elapsed_ns"],cold_ms=arm["capture_ms"],
                itl_ns={str(q):gaps[ceil(len(gaps)*q/100)-1] for q in (50,95)},
                indexed_history_positions_per_physical_layer=gathered,attention_calls_per_physical_layer=calls,
                charges=charges)


def cover(options):
    @cache
    def minimum(histories,positions):
        if histories==positions==0:
            return 0
        return min(ns+minimum(max(0,histories-m),max(0,positions-w)) for m,w,ns in options)
    return minimum


def price(rows,core,heads):
    core_menu=[(r["histories"],r["positions"],r["ns"]) for r in core["menu"]]
    head_menu=[(r["w"],r["w"],round(1e6*r["ms"])) for r in heads]
    ordinary=next(r for r in rows if r["policy"]=="cdb")
    base=0
    for menu,col in ((core_menu,1),(head_menu,2)):
        # Ordinary may partition into measured calls with one logical position per independent history.
        single={w:min(t for m,k,t in menu if m==k==w) for w in {w for m,w,_ in menu if m==w}}
        @cache
        def exact(n):
            return min(t+exact(n-w) for w,t in single.items() if w<=n) if n else 0
        base+=sum(exact(charge[col]) for charge in ordinary["charges"])
    core_cost,head_cost=cover(core_menu),cover(head_menu)
    result=[]
    for r in rows:
        # Grant different physical partitions, padding and oracle batching of all readouts in a pass.
        cost=sum(core_cost(m,w)+head_cost(n,n) for m,w,n in r["charges"])
        total=sum(r["paid_by_visit"])
        free=[]
        for cap in (16,64):
            c=min(ns/w for _,w,ns in core_menu if w<=cap)
            h=min(ns/w for _,w,ns in head_menu if w<=cap)
            free.append(dict(max_width=cap,ratio=base/(total*c+r["readouts"]*h)))
        result.append(dict(policy=r["policy"],ordinary_feasible_ns=base,min_same_pass_ns=cost,
                           same_pass_ratio_upper=base/cost,favorable_5pct_upper=base*1.05/(cost*.95),
                           same_total_work_free_reordering=free))
    return dict(length=core["length"],arms=result)


def main(args):
    records=[json.loads(l) for l in args.service.read_bytes().splitlines()]
    setup=records[0]
    if records[-1]["kind"]!="complete" or setup["model"]!="ouro":
        raise ValueError("incomplete service")
    raw=args.tokens.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=setup["token_id_sha256"]:
        raise ValueError("different original prompt tokens")
    ids=json.loads(raw)
    refs=[next(r for r in records if r["kind"]=="reference" and r["row"]==rid) for rid in setup["group"]]
    prompts=[ids[str(r["row"])]["ouro"] for r in refs]
    rows=[]
    for arm in (r for r in records if r["kind"]=="service"):
        for ref in refs:
            audit=next(r for r in records if r["kind"]=="audit" and r["row"]==ref["row"] and r["policy"]==arm["policy"])
            actual=[(r["word"],r["logits_sha"],r["kv_sha"]) for r in audit["checks"]]
            if not audit["matched"] or actual!=list(zip(ref["words"][1:],ref["logits"],ref["kv"],strict=True)):
                raise ValueError("missing original full-depth continuation")
        rows.append(replay(arm,refs,prompts,setup))
    curves=[]
    for path in args.curves:
        records=[json.loads(l) for l in path.read_bytes().splitlines()]
        if (records[0]["model"],records[0]["depth"],records[-1]["kind"])!=("ouro",setup["depth"],"complete"):
            raise ValueError("unrelated head price")
        curves.extend(records)
    panels=[p for p in json.loads(args.core.read_bytes())["panels"]
            if p["model"]=="ouro" and p["depth"]==setup["depth"] and p["length"] in (128,512)]
    bounds=[price(rows,p,prices(curves,p["length"])["head"]) for p in panels]
    for r in rows:
        del r["charges"]
    sources=[dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in (args.service,args.core,*args.curves)]
    with args.output.open("x") as out:
        json.dump(dict(scope="Observed decisions, uniform measured length, additive stage menu. "
                             "Same-pass relaxations grant zero host/sampling costs and free padding. "
                             "These ratios do not bound different decisions, unknown kernels or SLO goodput.",
                       inputs=sources,rows=rows,price_bounds=bounds),out,allow_nan=False,separators=(",",":"))
        out.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("service","tokens","core","output"):
        p.add_argument(name,type=Path)
    p.add_argument("curves",nargs="+",type=Path)
    main(p.parse_args())
