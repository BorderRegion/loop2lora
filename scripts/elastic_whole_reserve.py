"""Construct cap-safe ordinary native reservations on every original arrival."""
import argparse
from collections import deque
from dataclasses import dataclass, replace
import json
from pathlib import Path

from elastic_arrival_schedule import RULE
from elastic_entry_wave import buffered_delivery
from elastic_role_witness import publish_credit
from elastic_whole_inputs import CAPACITY, data, event_writer, full_window, outcome, prices


QUANTUM = 4


@dataclass
class Live:
    offer: object
    words: int
    loops: int
    credit: tuple

    def due(self):
        due, queued = self.credit
        return due + queued * self.offer.gap


def step(s, finish):
    s.loops += QUANTUM
    if s.loops < s.offer.depth:
        return False
    s.loops = 0
    s.words += 1
    s.credit = publish_credit(s.credit, finish, 1, s.offer.gap)
    return True


def first(o, time):
    return Live(o, 1, 0, publish_credit((o.first_due, 0), time, 1, o.gap))


def duration(group, live, core, head):
    terminals = sum(live[r].loops + QUANTUM == live[r].offer.depth for r in group)
    return QUANTUM * core[len(group)] + head[terminals]


def choose(live, now, core, head):
    # Earliest latest start, assuming the remaining loops of this token run alone.
    tail = {r: (s.offer.depth-s.loops)*core[1]+head[1] for r, s in live.items()}
    ordered = sorted(live, key=lambda r: (live[r].due()-tail[r], r))
    for n in reversed(range(1, min(len(ordered), len(core)-1)+1)):
        group = ordered[:n]
        finish = now + duration(group, live, core, head)
        selected = set(group)
        for r, s in live.items():
            rest = s.offer.depth - s.loops - QUANTUM * (r in selected)
            if finish + (rest*core[1]+head[1] if rest else 0) > s.due():
                break
        else:
            return group, finish
    return None


def reservation(live, now, core, head):
    trial = {r: replace(s) for r, s in live.items() if s.words < s.offer.cap}
    order = deque()
    while trial:
        selected = choose(trial, now, core, head)
        if selected is None:
            return None
        group, now = selected
        order.append(tuple(group))
        for r in group:
            s = trial[r]
            if step(s, now) and s.words == s.offer.cap:
                del trial[r]
    return order


def memory(live, o, capacity):
    by_depth = {r["depth"]: r for r in capacity["models"]["ouro"]}
    offers = [s.offer for s in live.values()] + [o]
    return by_depth[4]["bf16_known_resident_weight_bytes"] + sum(
        (v.prompt+v.cap)*by_depth[v.depth]["full_kv_bytes_per_position"] for v in offers)


def run(offers, lengths, pref, core, head, policy, capacity, cutoff, *, defer_idle=False,
        prefill_guard=None, background_after_miss=False):
    """Observe each offered length only at its EOS; admission always reserves the announced cap."""
    now = cursor = peak_bytes = 0
    live, waiting, ready, declined = {}, [], {}, {}
    background = {}
    actions, admission = [], []
    order = deque()
    while cursor < len(offers) or waiting or live or background:
        if not live and not waiting and not background:
            now = max(now, offers[cursor].release)
        while cursor < len(offers) and offers[cursor].release <= now:
            waiting.append(offers[cursor])
            cursor += 1
        waiting.sort(key=lambda o: (o.first_due, o.row))
        if defer_idle and not live:
            eligible = [o for o in waiting if now + o.estimate <= o.first_due
                        and (policy not in ("dev_edf", "reserve_dev") or o.announced_work <= cutoff)]
            if len(eligible) == 1:
                latest_start = eligible[0].first_due - eligible[0].estimate
                if now < latest_start:
                    # The timeout is precomputed. The arrival stream can wake an idle device early.
                    next_arrival = offers[cursor].release if cursor < len(offers) else latest_start
                    now = min(latest_start, next_arrival)
                    continue
        issued = False
        for o in waiting[:]:
            r = o.row
            predicted = now + o.estimate
            if predicted > o.first_due or (policy in ("dev_edf","reserve_dev") and o.announced_work > cutoff):
                declined[r] = "development_prefill_deadline" if predicted > o.first_due else "development_work"
                waiting.remove(o)
                continue
            if live and prefill_guard is not None and now + prefill_guard[r] > o.first_due:
                declined[r] = "development_tail_deadline"
                waiting.remove(o)
                continue
            if not policy.startswith("reserve") and live:
                continue
            needed = memory({**background, **live} if background else live, o, capacity)
            if needed > capacity["memory_cap_bytes"]:
                continue
            after = {**live, r: first(o, predicted)}
            plan = reservation(after, predicted, core, head)
            if plan is None:
                if not live:
                    declined[r] = "no_solo_reservation"
                    waiting.remove(o)
                continue
            start, now = now, now + pref[r]
            live[r] = first(o, now)
            ready[r] = [now]
            peak_bytes = max(peak_bytes, needed)
            actions.append(["prefill", start, now, r])
            admission.append([r, o.release, start, predicted, len(plan)])
            order = plan
            waiting.remove(o)
            if lengths[r] == 1:
                del live[r]
            elif background_after_miss and now > o.first_due:
                background[r] = live.pop(r)
            issued = True
            break
        if issued:
            continue
        if not live:
            if background:
                row = next(iter(background))
                finish = now + duration([row], background, core, head)
                actions.append(["core", now, finish, [row]])
                now = finish
                if step(background[row], now):
                    ready[row].append(now)
                    if background[row].words == lengths[row]:
                        del background[row]
            continue
        while order:
            group = [r for r in order.popleft() if r in live]
            if group:
                break
        else:
            raise ValueError("committed native reservation ran out of work")
        finish = now + duration(group, live, core, head)
        actions.append(["core", now, finish, group])
        now = finish
        for r in group:
            s = live[r]
            if step(s, now):
                ready[r].append(now)
                if s.words == lengths[r]:
                    del live[r]
    clients = []
    for o in offers:
        if o.row not in ready:
            assert o.row in declined
            continue
        times = ready[o.row]
        sent, peak = buffered_delivery(times, o, 32)
        assert len(sent) == lengths[o.row]
        gap = max((b-a for a,b in zip(sent, sent[1:])), default=0)
        clients.append(dict(row=o.row, words=len(sent), first=sent[0], last=sent[-1],
                            max_gap=gap, peak=peak, passed=sent[0] <= o.first_due and gap <= o.gap))
    return dict(passed=[c["row"] for c in clients if c["passed"]], clients=clients, declined=declined,
                admission=admission, max_weights_and_reserved_kv_bytes=peak_bytes, drain_ns=now, actions=actions)


def main(output):
    refs, _, core, head, _, observed, sources = data()
    cutoff = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    capacity = json.loads(CAPACITY.read_bytes())
    panels = {}
    event_path = output.with_name(output.stem+"-actions.jsonl.gz")
    with event_writer(event_path) as log:
        for q in (2, 3):
            for scale in (1, 20):
                full = full_window(q, scale)
                for mask, offers in (("all", full), ("known", [o for o in full if o.row in refs and refs[o.row]["complete"]])):
                    for price in ("dev", "paid"):
                        pref = prices(offers, observed, price)
                        for world in (("cap", "earliest", "announced") if mask == "all" else ("cap",)):
                            lens = {o.row: o.cap if world == "announced" else outcome(o, refs, world) for o in offers}
                            for policy in ("reserve", "reserve_dev", "edf", "dev_edf"):
                                name = f"q{q}/x{scale}/{mask}/{price}/{world}/{policy}"
                                result = run(offers, lens, pref, core, head, policy, capacity, cutoff)
                                events = result.pop("actions")
                                if policy.startswith("reserve") or (price=="dev" and mask=="all" and world=="cap"):
                                    log.write(json.dumps([name, events], separators=(",",":"))+"\n")
                                result["dispatches"] = len(events)
                                panels[name] = result
    with output.open("x") as f:
        json.dump(dict(sources=sources, observed_first_token_samples=observed, panels=panels,
                       scope="All 48 offered clients. Ordinary native, 4-loop quanta, no future arrivals or hidden EOS in admission. "
                             "At announced lengths, unused post-EOS reservations can be kept idle. Paired price sensitivity uses "
                             "historical first-token samples after ingress; true wall time, other memory, and controller overhead remain unmeasured."),
                  f, separators=(",",":"))
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
