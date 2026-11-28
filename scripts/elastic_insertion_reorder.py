"""Construct fully paid ordinary native calendars for an old cohort and one additional arrival."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_clock import PANELS, Panel, inputs
from elastic_whole_audit import public_clock
from elastic_whole_inputs import event_writer
from elastic_whole_reserve import choose, first, run, step


def contracts(panel, fairness):
    limits = {}
    for c in panel.rec["clients"]:
        r = c["row"]
        if not c["passed"] and fairness:
            limits[r] = replace(panel.by[r], first_due=c["first"], gap=c["max_gap"])
    return panel.by | limits


def client_clock(actions, panel, lengths, limits):
    time = peak = 0
    ready, loops = {}, {}
    active = set()
    sizes = {r["depth"]: r for r in panel.capacity["models"]["ouro"]}
    for tag, a, b, value in actions:
        assert time <= a < b
        time = b
        if tag == "prefill":
            r = value
            assert r not in ready and a >= panel.by[r].release and b-a == panel.pref[r]
            ready[r], loops[r] = [b], 0
            active.add(r)
            peak = max(peak, sizes[4]["bf16_known_resident_weight_bytes"]+
                       sum((panel.by[i].prompt+panel.by[i].cap)*sizes[panel.by[i].depth]["full_kv_bytes_per_position"]
                           for i in active))
            if lengths[r] == 1:
                active.remove(r)
            continue
        assert tag=="core" and len(set(value)) == len(value) and set(value) <= active
        terminal = 0
        for r in value:
            loops[r] += 4
            if loops[r] % panel.by[r].depth == 0:
                ready[r].append(b)
                terminal += 1
                if len(ready[r]) == lengths[r]:
                    active.remove(r)
        assert b-a == 4*panel.core[len(value)]+panel.head[terminal]
    assert not active and set(ready) == set(lengths)
    assert peak <= panel.capacity["memory_cap_bytes"]
    clients = {}
    for r, ts in ready.items():
        assert len(ts) == lengths[r] and loops[r] == (lengths[r]-1)*panel.by[r].depth
        sent, d = public_clock(limits[r],ts)
        clients[r] = dict(words=len(ts), ready_first=ts[0], first=sent[0], last=sent[-1],
                          max_gap=d["max_gap"], buffer=d["peak"],
                          passed=sent[0] <= panel.by[r].first_due and d["max_gap"] <= panel.by[r].gap)
    return dict(clients=clients, drain_ns=time, weight_and_reserved_kv_bytes=peak)


def prefill_orders(rows, offers, pref, start=0, prefix=()):
    if not rows:
        yield prefix
        return
    for r in sorted(rows, key=lambda r:(offers[r].first_due-pref[r],r)):
        o = offers[r]
        t = max(start,o.release)+pref[r]
        if t <= o.first_due and all(max(t,offers[j].release)+pref[j] <= offers[j].first_due for j in rows if j!=r):
            yield from prefill_orders(rows-{r},offers,pref,t,prefix+(r,))


def booked_order(panel, order, offers, lengths, late):
    latest = [0]*len(order)
    next_start = 10**22
    for i in reversed(range(len(order))):
        r = order[i]
        latest[i] = next_start = min(next_start,offers[r].first_due)-panel.pref[r]
        if next_start < offers[r].release:
            return None
    now = index = 0
    live, actions = {}, []
    while index < len(order) or live:
        chosen = choose(live, now, panel.core, panel.head) if live else None
        if index < len(order):
            r = order[index]
            o = offers[r]
            if now > latest[index]:
                return None
            if not live:
                now = max(now, o.release)
            can_decode = chosen is not None and chosen[1] <= latest[index]
            if now < o.release and not can_decode:
                now = o.release
            finish = now+panel.pref[r]
            protected = all(finish+(s.offer.depth-s.loops)*panel.core[1]+panel.head[1] <= s.due()
                            for s in live.values())
            if now >= o.release and protected and (not late or not can_decode):
                actions.append(["prefill",now,finish,r])
                now = finish
                if lengths[r] > 1:
                    live[r] = first(o,now)
                index += 1
                continue
            if not can_decode:
                return None
        if not chosen:
            return None
        selected, finish = chosen
        actions.append(["core",now,finish,selected])
        now = finish
        for r in selected:
            if step(live[r],finish) and live[r].words == lengths[r]:
                del live[r]
    return actions


def drain_failed(actions, rows, panel, lengths):
    now=actions[-1][2] if actions else 0
    for r in sorted(rows):
        t=max(now,panel.by[r].release)
        now=t+panel.pref[r]
        actions.append(["prefill",t,now,r])
        for _ in range(lengths[r]-1):
            for q in range(panel.by[r].depth//4):
                t=now
                now+=4*panel.core[1]+panel.head[int(4*(q+1)==panel.by[r].depth)]
                actions.append(["core",t,now,[r]])


def witness(panel, wanted, lengths, keep_late):
    limits = contracts(panel, keep_late)
    late = panel.admitted - panel.protected
    target = set(wanted) | (late if keep_late else set())
    def check(actions, rule):
        if actions is None:
            return None
        if not keep_late:
            drain_failed(actions,late,panel,lengths)
        result = client_clock(actions,panel,lengths,limits)
        if any(not result["clients"][r]["passed"] for r in wanted):
            return None
        if keep_late and any(result["clients"][r]["first"]>limits[r].first_due or
                             result["clients"][r]["max_gap"]>limits[r].gap for r in late):
            return None
        return result | dict(rule=rule),actions
    # A named cohort is hindsight admission. Within it this dispatcher only sees
    # the original estimates, the current clock, and an EOS after actual generation.
    rows=sorted((limits[r] for r in target),key=lambda o:(o.release,o.row))
    rec=run(rows,lengths,panel.pref,panel.core,panel.head,"reserve",panel.capacity,0)
    if {c["row"] for c in rec["clients"]} == target:
        result=check(rec["actions"],"cohort_native_reservation")
        if result:
            return result
    for order in prefill_orders(target,limits,panel.pref):
        for late_issue in (False, True):
            acts=booked_order(panel,order,limits,lengths,late_issue)
            result=check(acts,"latest_start" if late_issue else "first_safe_start")
            if result:
                return result
    return None


def main(clock,output):
    shared=inputs()
    panels={}
    with event_writer(output.with_name("reorder-actions.jsonl.gz")) as log:
        for name in PANELS:
            p=Panel(name,shared)
            variants={}
            for fair in (True,False):
                mode="protect_prior_late" if fair else "background_tail"
                successes={}
                for o in p.offers:
                    r=o.row
                    if r in p.admitted:
                        continue
                    rows=p.admitted|{r}
                    lengths={i:p.by[i].cap for i in rows}
                    observed={i:len(p.refs[i]["words"]) if i in p.refs and p.refs[i]["complete"] else l
                              for i,l in lengths.items()}
                    worlds=[("public",lengths)]
                    if observed!=lengths:
                        worlds.append(("native_complete",observed))
                    for world, lens in worlds:
                        solution=witness(p,p.protected|{r},lens,fair)
                        if solution:
                            report,actions=solution
                            successes[r]=dict(world=world,**report)
                            log.write(json.dumps([name,mode,[r],world,actions],separators=(",",":"))+"\n")
                            break
                variants[mode]=successes
            panels[name]=variants
    with output.open("x") as f:
        json.dump(dict(source=digest(clock),panels=panels, scope="Ordinary native witnesses with hindsight "
                       "admission. All incumbent arrivals including already late work finish. "
                       "Search failures do not exclude other ordinary calendars."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clock",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.clock,args.output)
