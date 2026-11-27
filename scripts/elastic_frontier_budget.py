"""Solve the two-request true-prefix scheduling relaxation, including actual successor work."""

import argparse
from functools import cache
from itertools import product
import json
from pathlib import Path

from elastic_block_report import read_log, sha
from elastic_entry_clock import WidthPrices
from elastic_stage_bound import prices


def lane_moves(reveal, horizon):
    @cache
    def moves(state):
        head = next((i for i,v in enumerate(state) if v<4),horizon)
        eligible = []
        known = True
        for i in range(head,min(horizon,head+2)):
            if i:
                known = state[i]>0 or (known and state[i-1]>=reveal[i-1])
            if known:
                eligible.append(i)
        result = []
        for flags in product((0,1),repeat=len(eligible)):
            new = list(state)
            selected = [i for i,take in zip(eligible,flags,strict=True) if take]
            for i in selected:
                new[i]+=1
            # Identical-visit neighbors may advance in a single causal row.
            if any(new[i]>new[i-1] for i in selected if i):
                continue
            ends = tuple(i+1 for i in selected if new[i]==4)
            result.append((tuple(new),len(selected),ends))
        return result
    return moves


class Schedule:
    def __init__(self,reveals,limits,core,head):
        h = len(reveals[0])+1
        if len(reveals[1])+1!=h:
            raise ValueError("unequal horizons")
        self.initial = ((0,)*h,)*2
        self.final = ((4,)*h,)*2
        self.limits = limits
        moves = [lane_moves(q,h) for q in reveals]
        states = [{self.initial}] + [set() for _ in range(8*h)]
        self.edges = {}
        for level in range(8*h):
            for state in sorted(states[level]):
                edges = []
                for a,b in product(moves[0](state[0]),moves[1](state[1])):
                    width = a[1]+b[1]
                    if not width:
                        continue
                    end = a[0],b[0]
                    deadlines = [j*limits[s] for s,p in enumerate((a,b)) for j in p[2]]
                    commits = len(deadlines)
                    cost = core.cost(width,1)[0]
                    if head is not None and commits:
                        cost += head.cost(commits,1)[0]
                    resetting = bool(a[2]),bool(b[2])
                    edges.append((end,cost,min(deadlines) if deadlines else None,width,commits,resetting))
                    states[level+width].add(end)
                self.edges[state] = edges
        self.levels = [sorted(group) for group in states]

    def solve(self,extra,save=False):
        # Earlier time at identical frontiers dominates under absolute paced deadlines.
        times,previous = {self.initial:0},{}
        for group in self.levels[:-1]:
            for state in group:
                if state not in times:
                    continue
                for end,cost,due,width,commits,_ in self.edges[state]:
                    t = times[state]+cost+extra
                    if (due is None or t<=due) and t<times.get(end,10**24):
                        times[end]=t
                        if save:
                            previous[end] = (state,width,commits)
        if self.final not in times:
            return None
        if not save:
            return times[self.final]
        steps,receipts = [],[[],[]]
        point = self.final
        while point!=self.initial:
            start,width,commits = previous[point]
            steps.append(dict(width=width,commits=commits,arrival_ns=times[point],
                              advanced=[[s,i,v] for s in (0,1) for i,v in enumerate(point[s])
                                        if v!=start[s][i]]))
            point=start
        steps.reverse()
        for step in steps:
            for s,i,v in step["advanced"]:
                if v==4:
                    if len(receipts[s])!=i:
                        raise ValueError("out-of-order witness")
                    receipts[s].append(step["arrival_ns"])
        gaps = [max(b-a for a,b in zip([0]+ts,ts)) for ts in receipts]
        if not all(t<=k*d for ts,d in zip(receipts,self.limits,strict=True) for k,t in enumerate(ts,1)):
            raise ValueError("witness misses a cumulative deadline")
        return dict(steps=steps,immediate_worst_gap_ns=gaps,
                    immediate_pass=all(g<=d for g,d in zip(gaps,self.limits,strict=True)))

    def immediate(self,extra,save=False):
        # At the same native frontier, no larger age on either active stream dominates.
        # The clock is stationary, so absolute elapsed time is unnecessary for this test.
        labels = {self.initial:{(0,0)}}
        previous = {}
        for group in self.levels[:-1]:
            for state in group:
                if state not in labels:
                    continue
                live = state[0][-1]<4,state[1][-1]<4
                for end,cost,_,width,commits,reset in self.edges[state]:
                    duration=cost+extra
                    for ages in labels[state]:
                        elapsed = ages[0]+duration,ages[1]+duration
                        if any(live[s] and elapsed[s]>self.limits[s] for s in (0,1)):
                            continue
                        new = tuple(0 if reset[s] or not live[s] else elapsed[s] for s in (0,1))
                        others = labels.setdefault(end,set())
                        if any(a<=new[0] and b<=new[1] for a,b in others):
                            continue
                        dominated = {p for p in others if new[0]<=p[0] and new[1]<=p[1]}
                        others.difference_update(dominated)
                        others.add(new)
                        if save:
                            previous[end,new]=(state,ages,width,commits,duration)
        if self.final not in labels:
            return None
        if not save:
            return True
        state,ages = self.final,min(labels[self.final])
        steps=[]
        while state!=self.initial:
            parent,prior,width,commits,ns=previous[state,ages]
            steps.append(dict(width=width,commits=commits,duration_ns=ns,
                              advanced=[[s,i,v] for s in (0,1) for i,v in enumerate(state[s])
                                        if v!=parent[s][i]]))
            state,ages=parent,prior
        steps.reverse()
        receipts=[[],[]]
        elapsed=0
        for step in steps:
            elapsed+=step["duration_ns"]
            for s,i,v in step["advanced"]:
                if v==4:
                    if i!=len(receipts[s]):
                        raise ValueError("out-of-order immediate witness")
                    receipts[s].append(elapsed)
        gaps=[max(b-a for a,b in zip([0]+ts,ts)) for ts in receipts]
        if not all(g<=d for g,d in zip(gaps,self.limits,strict=True)):
            raise ValueError("dominating label lost a real deadline")
        return dict(steps=steps,immediate_worst_gap_ns=gaps,immediate_pass=True)

    def threshold(self,mode):
        solve = self.immediate if mode=="immediate" else self.solve
        if solve(0) is None:
            return dict(feasible_at_zero=False)
        lo,hi = 0,max(self.limits)+1
        while hi-lo>1:
            mid = (hi+lo)//2
            if solve(mid) is None:
                hi=mid
            else:
                lo=mid
        return dict(feasible_at_zero=True,max_extra_ns=lo,first_infeasible_ns=hi,
                    reachable_states=sum(len(g) for g in self.levels),witness=solve(lo,True))


def price_arm(arm,limits,core,head):
    clocks = [[],[]]
    t = 0
    until_both = None
    prefix = []
    for tick in arm["ticks"]:
        width = len(tick["rows"])
        terminal = [(s,i) for s,v,i,*_ in tick["readouts"] if v==3]
        t += core.cost(width,1)[0] + head.cost(len(terminal),int(bool(terminal)))[0]
        if until_both is None:
            prefix.append(width)
        for s,i in terminal:
            if len(clocks[s])!=i:
                raise ValueError("non-native delivery order")
            clocks[s].append(t)
        if until_both is None and all(clocks):
            until_both=t
    gaps = [max(b-a for a,b in zip([0]+ts,ts)) for ts in clocks]
    return dict(policy=arm["policy"],order=arm["order"],first_pair_widths=prefix,first_receipts_ns=[ts[0] for ts in clocks],
                worst_gaps_ns=gaps,full_work_ns=t,priced_commits=list(map(len,clocks)),
                priced_passing=sum(g<=d for g,d in zip(gaps,limits,strict=True)))


def first_pair_certificate(core, head, depth, deadline):
    one, two = (core.cost(w,1)[0] for w in (1,2))
    terminal = head.cost(2,1)[0]
    if two > 2*one or terminal > 2*head.cost(1,1)[0]:
        raise ValueError("width menu lacks serial partitions")
    # Remove every row except the two first native inputs. If n passes remain,
    # exactly 2*depth-n of them contain both. Padding makes each tariff monotone.
    floors = {n:depth*two + (n-depth)*(2*one-two) + terminal for n in range(depth,2*depth+1)}
    extra = deadline - floors[depth]
    return dict(depth=depth, core_one_ns=one, core_two_ns=two, terminal_two_ns=terminal,
                first_pair_lower_ns_by_nonempty_passes=floors, floor_attained_by_native_lockstep_ns=floors[depth],
                common_deadline_ns=deadline, max_tax_ns=extra//depth if extra>=0 else None,
                free_heads_max_tax_ns=(deadline-depth*two)//depth if deadline>=depth*two else None)


def main(args):
    entry=Path("evidence/214/entry-clocks.json")
    old=json.loads(entry.read_bytes())
    core=WidthPrices((int(w),p) for w,p in old["price_menus_ns"]["bare_core"].items())
    tables=[Path(f"evidence/207/ouro4-l{l}-curves.jsonl") for l in (128,512)]
    heads=[]
    for p in tables:
        data=read_log(p)
        if data[-1]["kind"]!="complete" or data[0]["model"]!="ouro" or data[0]["depth"]!=4:
            raise ValueError("unexpected native head calibration")
        for length in data[0]["lengths"]:
            heads.extend((r["w"],round(1e6*r["ms"])) for r in prices(data,length)["head"])
    head=WidthPrices(heads)
    reports=[]
    for p in args.logs:
        log=read_log(p)
        panel=next(r for r in old["panels"] if r["panel"]==log[0]["panel"])
        if log[-1]["kind"]!="complete" or log[0]["mode"]!="semantic":
            raise ValueError("need a complete semantic trace")
        refs=[r for r in log if r["kind"]=="reference"]
        original=read_log(Path("evidence/213")/(panel["panel"]+"-service.jsonl"))
        parent=[r for r in original if r["kind"]=="reference"]
        # Shallow words are input- and RNG-dependent. Only transfer observed signals between
        # native starts if the first word, every subsequent word, logit and valid KV agree.
        same=[all(b[k]==a[k][:len(b[k])] for k in ("words","logits","kv"))
              and (a["row"],a["seed"],a["mode"])==(b["row"],b["seed"],b["mode"])
              for a,b in zip(parent,refs,strict=True)]
        limits=[r["itl_ns"] for r in refs]
        n=min(len(r["words"])-1 for r in refs)
        cases={"native":[[4]*(n-1) for _ in refs],"all_inputs_given":[[0]*(n-1) for _ in refs]}
        if all(same):
            cases["observed_shallow_oracle"]=[v[:n-1] for v in panel["min_observed_matching_depth"]]
        bounds={}
        free_heads={}
        for k,q in cases.items():
            schedule=Schedule(q,limits,core,head)
            bounds[k]={mode:schedule.threshold(mode) for mode in ("immediate","paced")}
            # This relaxation also grants early head delivery within the last dispatch,
            # up to its Core boundary. It bounds any saving from splitting terminal heads.
            headless=Schedule(q,limits,core,None)
            free_heads[k]={mode:headless.threshold(mode).get("max_extra_ns") for mode in ("immediate","paced")}
        arms=[price_arm(r,limits,core,head) for r in log if r["kind"]=="service"]
        certificate=None
        if limits[0]==limits[1]:
            certificate=first_pair_certificate(core,head,4,limits[0])
            for key in cases:
                for mode in ("immediate","paced"):
                    if (bounds[key][mode].get("max_extra_ns")!=certificate["max_tax_ns"]
                            or free_heads[key][mode]!=certificate["free_heads_max_tax_ns"]):
                        raise ValueError("two-clock scheduler disagrees with the first-pair certificate")
        reports.append(dict(panel=panel["panel"],native_prefix_hashes_match_prior=same,limits=limits,horizon=n,
                            bounds=bounds,free_terminal_heads_max_extra_ns=free_heads,
                            common_deadline_certificate=certificate,logical_schedule_prices=arms))
    parents=[Path("evidence/213")/(panel["panel"]+"-service.jsonl") for panel in reports]
    args.output.write_text(json.dumps(dict(sources={str(p):sha(p) for p in [entry,*tables,*parents,*args.logs]},
                          head_menu_ns=head.menu,panels=reports,
                          scope="Serial native Core menu plus minimum terminal projection; free partial heads, RNG "
                                "and overhead except variable per-pass tax. At most two in-flight positions per "
                                "request. Cumulative deadlines allow host buffering. Prices are conditional."),
                          separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("logs",nargs="+",type=Path)
    main(p.parse_args())
