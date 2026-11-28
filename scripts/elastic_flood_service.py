"""Price causal Floodgates proposals and matched role-separated or mixed schedules on a native arrival window."""

import argparse
from dataclasses import dataclass, field
from itertools import accumulate
import json
import operator
from pathlib import Path

from elastic_arrival_envelope import CORE, MANIFEST, digest
from elastic_arrival_schedule import RULE, costs, load_refs, prefill_prices
from elastic_entry_sources import LOGS
from elastic_entry_wave import buffered_delivery
from elastic_mixed_draft_bound import PACKET, whole_packet_tariff


ROOT = Path("evidence/219")
TAPES = [ROOT / "public-drafts.jsonl", ROOT / "public-remaining.jsonl"]


def load_tapes(refs, paths=None):
    tapes = {}
    for path in TAPES if paths is None else paths:
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert records[-1]["kind"] == "complete"
        for r in records:
            if r["kind"] == "context":
                row = r["row"]
                assert row not in tapes and r["words"] == len(refs[row]["words"])
                tapes[row] = []
            if r["kind"] == "proposals":
                seq = tapes[r["row"]]
                assert len(seq) == r["first"]
                for words, probs in zip(r["ids"], r["probabilities"], strict=True):
                    assert len(words) == len(probs) == PACKET-1 and all(0 <= p <= 1 for p in probs)
                    seq.append((words, probs))
            if r["kind"] == "row_complete":
                assert len(tapes[r["row"]]) == r["anchors"] == len(refs[r["row"]]["words"]) - 1
    return tapes


def matched(proposals, future):
    return next((i for i, (a, b) in enumerate(zip(proposals, future)) if a != b),
                min(len(proposals), len(future)))


def isolated(offer, end, prefill, gold, tape, core, head, draft_price, source, check_each_block=True):
    """Earliest feasible last ready time, granting perfect block selection and unbounded output buffering."""
    n = len(gold)
    times = [None] * n
    path = [None] * n
    start = offer.release + prefill
    if start <= min(end, offer.first_due):
        times[0] = start
    for i in range(n - 1):
        if times[i] is None:
            continue
        correct = min(PACKET-1, n-i-1) if source == "perfect" else matched(tape[i][0], gold[i+1:])
        limit = 1 if source == "native" else min(n-1-i, correct+1)
        for count in range(1, limit + 1):
            price = offer.depth * core[count] + head[count]
            if count > 1 and source != "free_actual":
                price += (draft_price(i) if callable(draft_price) else draft_price) + head[PACKET]
            finish = times[i] + price
            due = offer.first_due + (i+1)*offer.gap if check_each_block else offer.first_due + (n-1)*offer.gap
            if finish > min(end, due):
                continue
            if times[i+count] is None or finish < times[i+count]:
                times[i+count], path[i+count] = finish, (i, count)
    furthest = max((i for i, t in enumerate(times) if t is not None), default=-1)
    blocks = []
    at = furthest
    while at > 0:
        at, count = path[at]
        blocks.append(count)
    return dict(reachable_words=furthest+1, total_words=n, finish_ns=times[-1], blocks=list(reversed(blocks)))


@dataclass
class Lane:
    offer: object
    words: list
    ready: list
    phase: str = "choose"
    visit: int = 0
    width: int = 1
    draft: list = field(default_factory=list)

    def remaining(self):
        return self.offer.cap - len(self.ready)

    def deadline(self):
        # Reproduce the 32-token online publisher up to the next missing word.
        due, queued = self.offer.first_due, 0
        for ready in self.ready:
            while queued and due <= ready:
                queued -= 1
                due += self.offer.gap
            queued += 1
            if ready >= due or queued >= 32:
                queued -= 1
                due = ready + self.offer.gap
        return due + queued * self.offer.gap


def choose_phase(lane, arm, now, core, head, draft):
    if arm == "native" or lane.remaining() == 1:
        return "verify"
    if arm in ("deadline","bounded"):
        one = lane.offer.depth * core[1] + head[1]
        if now + draft + one > lane.deadline():
            return "verify"
        largest = min(PACKET, lane.remaining())
        if all(draft + lane.offer.depth * core[w] + head[w] >= w * one for w in range(2, largest + 1)):
            return "verify"
    return "draft"


def allocate(lanes, tapes, arm, core, head, joint, now=None):
    # Only the just-paid predictions enter this decision. Each selected prefix gets a bonus target position.
    scores = []
    for i, lane in enumerate(lanes):
        words, probs = tapes[lane.offer.row][len(lane.ready)-1]
        lane.draft = words
        eligible = min(len(words), lane.remaining()-1)
        if 0 in words[:eligible]:
            eligible = words.index(0) + 1
        scores.extend((p, i, pos) for pos, p in enumerate(accumulate(probs[:eligible], operator.mul)))
    if arm == "uniform":
        scores.sort(key=lambda x:(x[2],x[1]))
    else:
        scores.sort(key=lambda x: (-x[0], x[2], x[1]))
    widths = [1] * len(lanes)
    best = None
    gain = float(len(lanes))
    draft_price = joint(len(lanes), 0) + head[len(lanes)*PACKET]
    depths = [s.offer.depth for s in lanes]
    due = [s.deadline() for s in lanes] if arm == "bounded" else []
    for k in range(len(scores)+1):
        if arm != "full" or k == len(scores):
            stage = sum(core[sum(w for w, d in zip(widths, depths) if d > v)] for v in range(max(depths)))
            heads = sum(head[sum(w for w, z in zip(widths, depths) if z == d)] for d in set(depths))
            lateness = 0
            if arm == "bounded":
                elapsed = now
                for step in range(1,max(depths)+1):
                    elapsed += core[sum(w for w,d in zip(widths,depths) if d >= step)]
                    elapsed += head[sum(w for w,d in zip(widths,depths) if d == step)]
                    for depth,deadline in zip(depths,due):
                        if depth == step:
                            lateness = max(lateness,elapsed-deadline)
            priority = -lateness, gain / (draft_price + stage + heads)
            if best is None or priority > best[0]:
                best = priority, widths[:]
        if k < len(scores):
            p, i, j = scores[k]
            assert widths[i] == j + 1
            widths[i] += 1
            gain += p
    for lane, w in zip(lanes, best[1], strict=True):
        lane.width, lane.phase, lane.visit = w, "verify", 0


def replay(offers, end, estimates, pref, refs, tapes, core, head, joint, arm, policy, assigned=None,
           protect_ingress=False, admit_idle=False, capacity=3):
    cutoff = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    todo, active, done, declined = list(offers), [], [], []
    now = offers[0].release
    log = []
    while todo or active:
        if not active:
            now = max(now, todo[0].release)
        if todo and todo[0].release <= now:
            o = todo.pop(0)
            if assigned is None:
                within_work_limit = estimates[o.row][1] <= cutoff or (admit_idle and not active)
                admit = len(active) < capacity and within_work_limit and now + pref[o.row] <= o.first_due
                if admit and protect_ingress:
                    admit = all(now + pref[o.row] + (s.offer.depth-s.visit)*core[s.width]+head[s.width]
                                <= s.deadline() for s in active)
            else:
                admit = o.row in assigned
            if not admit:
                declined.append(o.row)
                continue
            assert refs[o.row]["complete"] and o.row in tapes
            start = now
            now += pref[o.row]
            lane = Lane(o, refs[o.row]["words"], [now])
            (active if len(lane.words) > 1 else done).append(lane)
            log.append(dict(kind="prefill", row=o.row, begin=start, end=now))
            continue
        for s in active:
            if s.phase == "choose":
                effective = "native" if arm.startswith("binary") and len(active) > int(arm[6:]) else arm
                s.phase = choose_phase(s, effective, now, core, head, joint(1, 0) + head[PACKET])
        d = [s for s in active if s.phase == "draft"]
        v = [s for s in active if s.phase == "verify"]
        if policy == "separate_edf" and d and v:
            if min(s.deadline() for s in v) <= min(s.deadline() for s in d):
                d = []
            else:
                v = []
        if policy == "verify_first" and v:
            d = []
        width = sum(s.width for s in v)
        final = [s for s in v if s.visit + 1 == s.offer.depth]
        projections = len(d)*PACKET + sum(s.width for s in final)
        core_ns = joint(len(d), width)
        if policy == "split":
            core_ns = joint(len(d), 0) + core[width]
        begin = now
        now += core_ns + head[projections]
        receipt = dict(kind="tick", begin=begin, end=now, drafts=[s.offer.row for s in d],
                       verifies=[[s.offer.row, s.visit+1, s.width] for s in v],
                       head_rows=projections, committed=[])
        if d:
            allocate(d, tapes, arm, core, head, joint, now)
        for s in v:
            s.visit += 1
        for s in final:
            i = len(s.ready)
            correct = matched(s.draft[:s.width-1], s.words[i:])
            take = min(correct+1, len(s.words)-i)
            receipt["committed"].append([s.offer.row, i, correct, take])
            s.ready.extend([now] * take)
            s.phase, s.width, s.visit, s.draft = "choose", 1, 0, []
            if len(s.ready) == len(s.words):
                active.remove(s)
                done.append(s)
        log.append(receipt)
    clients = []
    for s in done:
        delivered, peak = buffered_delivery(s.ready, s.offer)
        max_gap = max((b-a for a, b in zip(delivered, delivered[1:])), default=0)
        passed = delivered[0] <= s.offer.first_due and max_gap <= s.offer.gap and delivered[-1] <= end
        clients.append(dict(row=s.offer.row, passed=passed, first=delivered[0], last=delivered[-1],
                            max_gap_ns=max_gap, words=len(delivered), buffer=peak))
    return dict(arm=arm, policy=policy, clients=sorted(clients, key=lambda c:c["row"]), declined=declined,
                end_ns=now, passed=[c["row"] for c in clients if c["passed"]], actions=log)


def main(output):
    offers, end, estimates, core, head = costs()
    refs = load_refs(LOGS)
    tapes = load_tapes(refs)
    joint = whole_packet_tariff(json.loads(CORE.read_bytes())["price_menus_ns"]["bare_core"])
    panels = {}
    for label in ("dev", "paid_guest"):
        pref = prefill_prices(label, estimates)
        solo = {}
        for o in offers:
            if o.row in tapes:
                solo[o.row] = {s: isolated(o, end, pref[o.row], refs[o.row]["words"], tapes[o.row], core,
                                           head, joint(1, 0), s) for s in ("native", "free_actual", "actual", "perfect")}
        results = []
        for arm in ("native", "full", "ranked", "deadline"):
            for policy in (("separate_edf",) if arm == "native" else ("separate_edf", "verify_first", "split", "mixed")):
                result = replay(offers, end, estimates, pref, refs, tapes, core, head, joint, arm, policy)
                ticks = [a for a in result["actions"] if a["kind"] == "tick"]
                result["joint_decisions"] = sum(bool(a["drafts"] and a["verifies"]) for a in ticks)
                result["ticks"] = len(ticks)
                result["drafts"] = sum(len(a["drafts"]) for a in ticks)
                if not (arm == "deadline" and policy in ("separate_edf", "mixed")):
                    result.pop("actions")
                results.append(result)
        panels[label] = dict(single_lane=solo, online=results)
    with output.open("x") as stream:
        json.dump(dict(sources={str(p):digest(p) for p in [*TAPES, *LOGS, MANIFEST, CORE, RULE]},
                       handback_ns=end, panels=panels, scope="Native words are frozen targets. CPU calibrated proposals "
                       "and priced dispatches only. First publication and every gap plus handback are checked."),
                  stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
