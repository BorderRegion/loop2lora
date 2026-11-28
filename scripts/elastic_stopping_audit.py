"""Verify EOS boxes, all client clocks and whole-window service bounds against the original offers."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest
from elastic_arrival_schedule import RULE
from elastic_stopping_controls import build_guard
from elastic_stopping_windows import read_native
from elastic_whole_audit import check_dual, public_clock
from elastic_whole_inputs import CAPACITY, data, full_window, outcome, prices
from elastic_whole_reserve import run


def load(path):
    return json.loads(path.read_bytes())


def numeric(mapping):
    return {int(k): v for k, v in mapping.items()}


def first_failure(times, client):
    # Independently flush each tested prefix as if it ended there. A first
    # impossible prefix remains impossible for every continuation.
    if public_clock(client, times)[1]["passed"]:
        return None
    low, high = 1, len(times)
    while low < high:
        mid = (low + high) // 2
        if public_clock(client, times[:mid])[1]["passed"]:
            low = mid + 1
        else:
            high = mid
    return low


class Calendar:
    def __init__(self, offers, refs, pref, core, head, capacity, cutoff, policy, **knobs):
        self.offers, self.by = offers, {o.row: o for o in offers}
        self.refs, self.pref, self.core, self.head = refs, pref, core, head
        self.capacity, self.cutoff, self.policy, self.knobs = capacity, cutoff, policy, knobs
        self.base = {o.row: [outcome(o, refs, w) for w in ("earliest", "cap")] for o in offers}

    def replay(self, lengths):
        rec = run(self.offers, lengths, self.pref, self.core, self.head, self.policy,
                  self.capacity, self.cutoff, **self.knobs)
        depth = {r["depth"]: r for r in self.capacity["models"]["ouro"]}
        resident = depth[4]["bf16_known_resident_weight_bytes"]
        kv = {r: (o.prompt + o.cap) * depth[o.depth]["full_kv_bytes_per_position"] for r, o in self.by.items()}
        guard = self.knobs.get("prefill_guard")
        demote = self.knobs.get("background_after_miss")
        active, background, ready = set(), {}, {}
        quanta = Counter()
        end = peak = 0
        admissions = []
        for kind, start, finish, group in rec["actions"]:
            assert end <= start < finish
            end = finish
            if kind == "prefill":
                r = group
                o = self.by[r]
                assert r not in ready and start >= o.release and finish - start == self.pref[r]
                assert start + o.estimate <= o.first_due
                assert not guard or not (active - background.keys()) or start + guard[r] <= o.first_due
                ready[r] = [finish]
                active.add(r)
                peak = max(peak, resident + sum(kv[i] for i in active))
                assert peak <= self.capacity["memory_cap_bytes"]
                admissions.append([r, o.release, start, start + o.estimate])
                if lengths[r] == 1:
                    active.remove(r)
                elif demote and finish > o.first_due:
                    background[r] = True
                continue
            assert kind == "core" and len(set(group)) == len(group) and set(group) <= active
            if set(group) & background.keys():
                assert active == background.keys() and group == [next(iter(background))]
            emitted = 0
            for r in group:
                quanta[r] += 4
                if quanta[r] % self.by[r].depth == 0:
                    ready[r].append(end)
                    emitted += 1
                    if len(ready[r]) == lengths[r]:
                        active.remove(r)
                        background.pop(r, None)
            assert finish - start == 4 * self.core[len(group)] + self.head[emitted]
        assert not active and end <= rec["drain_ns"] and peak == rec["max_weights_and_reserved_kv_bytes"]
        assert admissions == [entry[:4] for entry in rec["admission"]]
        assert set(ready) == self.by.keys() - rec["declined"].keys()
        assert len(rec["clients"]) == len(ready)
        for entry in rec["clients"]:
            r = entry["row"]
            _, details = public_clock(self.by[r], ready[r])
            assert len(ready[r]) == lengths[r] and entry == {"row": r, **details}
        return rec, ready

    def box(self, box, reported):
        ranges = self.base | box
        schedule, ready = self.replay({r: hi for r, (_, hi) in ranges.items()})
        failures = {r: j for r, ts in ready.items() if (j := first_failure(ts, self.by[r])) is not None}
        assert set(reported["admitted"]) == set(ready)
        assert set(reported["passed"]) == ready.keys() - failures.keys()
        eligible = [o for o in self.offers if o.row not in ready and
                    (self.policy not in ("reserve_dev", "dev_edf") or o.announced_work <= self.cutoff)]
        boundary = max([0, *(o.first_due - o.estimate + 1 for o in eligible), *(ts[0] for ts in ready.values()),
                        *(ready[r][j-1] for r, j in failures.items())])
        needed = {r: min(ranges[r][1]-1, bisect_left(ts, boundary)) for r, ts in ready.items()
                  if r in box or r not in self.refs or not self.refs[r]["complete"]}
        missing = {r: count for r, count in needed.items() if ranges[r][0]-1 < count}
        assert boundary == reported.get("boundary", reported.get("proof_boundary_ns"))
        assert missing == numeric(reported["missing"])
        if "failures" in reported:
            assert needed == numeric(reported["non_eos_required"])
            assert {r: ready[r][j-1] for r, j in failures.items()} == {
                r: v["ready_ns"] for r, v in numeric(reported["failures"]).items()}
        if not missing:
            short, earlier = self.replay({r: lo for r, (lo, _) in ranges.items()})
            assert schedule["passed"] == short["passed"] and ready.keys() == earlier.keys()
            assert [a for a in schedule["actions"] if a[1] < boundary] == [a for a in short["actions"] if a[1] < boundary]
            for r in short["passed"]:
                saved = [t - s for t, s in zip(ready[r], earlier[r])]
                assert 0 <= saved[0] and saved == sorted(saved)
        return missing

    def partition(self, tree, totals, initial=None):
        pending = [initial or {}]
        results = set()
        for node in tree["nodes"]:
            box = pending.pop()
            assert box == numeric(node["box"])
            missing = self.box(box, node)
            results.add(tuple(node["passed"]))
            totals["boxes"] += 1
            if missing:
                r, mid = node["split"]
                lo, hi = box.get(r, self.base[r])
                assert r in missing and lo <= mid < hi
                pending.extend([box | {r: [lo, mid]}, box | {r: [mid+1, hi]}])
            else:
                assert "split" not in node
                totals["verified_contraction_leaves"] += 1
        assert pending == [numeric(b) for b in tree["pending"]] and (not pending) == tree["exhaustive"]
        assert results == {tuple(e["passed"]) for e in tree["compatible_examples"]}
        return results


def reverse_prefills(offers, pref):
    # Reflect each permitted interval about a common horizon. All feasible
    # forward orders correspond bijectively to reversed feasible orders.
    horizon = max(o.first_due for o in offers)
    jobs = {o.row: (horizon - o.first_due, horizon - o.release - pref[o.row]) for o in offers}
    states = {frozenset(r for r, (a, b) in jobs.items() if a <= b): 0}
    for count in range(len(offers)+1):
        following = {}
        for remaining, t in states.items():
            for r in remaining:
                start = max(t, jobs[r][0])
                if start <= jobs[r][1]:
                    finish = start + pref[r]
                    after = frozenset(i for i in remaining if i != r and jobs[i][1] >= finish)
                    following[after] = min(finish, following.get(after, finish))
        if not following:
            return count
        states = following
    raise AssertionError("prefill cardinality exceeds the offered jobs")


def check_description(record, description, pref, offers):
    assert record["clients"] == description["clients"] and record["passed"] == description["passed"]
    assert record["declined"] == numeric(description["declined"])
    assert record["drain_ns"] == description["drain_ns"]
    assert record["max_weights_and_reserved_kv_bytes"] == description["weight_and_reserved_kv_bytes"]
    for r, release, start, predicted, _ in record["admission"]:
        assert description["admission"][str(r)] == dict(arrival=release, start=start, predicted=predicted,
                 actual=start+pref[r], first_due=offers[r].first_due, predicted_slack=offers[r].first_due-predicted)


def main(folder, native, output):
    inputs = {name: load(folder / (name + ".json")) for name in ("prior", "post", "cases", "controls", "capacity")}
    for doc in inputs.values():
        assert all(digest(Path(k)) == v for k, v in doc["sources"].items())
    refs, tapes, core, head, profiles, history, _ = data()
    assert all(list(t) == sorted(t) for t in (core, head))
    before = dict(refs)
    latest, _ = read_native(native, refs, history)
    raw = [json.loads(line) for line in native.read_bytes().splitlines()]
    plan = load(native.with_name("plan.json"))
    assert raw[0]["plan_sha256"] == digest(native.with_name("plan.json"))
    assert plan["e222_prior_sha256"] == digest(folder / "prior.json")
    manifest = {o["row"]: o for o in load(MANIFEST)["requests"]}
    target_words = controls = overlap = 0
    for i, expected in enumerate(plan["controls"] + plan["queries"]):
        start, actual = raw[2*i+1:2*i+3]
        r = expected["row"]
        assert start == {"kind": "begin", "row": r, "limit": expected["words"]}
        assert actual["row"] == r and actual["length"] == expected["prompt"] and actual["limit"] == expected["words"]
        assert actual["public_cap"] == expected["public_cap"] == manifest[r]["output_budget"]
        assert actual["token_sha256"] == manifest[r]["models"]["ouro"]["sha256"]
        assert actual["seed"] == manifest[r]["seed"] and actual["mode"] == manifest[r]["mode"]
        assert actual["depth"] == expected["depth"] == manifest[r]["ouro_depth"]
        if "expected" in expected:
            assert actual["kind"] == "control" and actual["words"] == expected["expected"] == before[r]["words"][:expected["words"]]
            controls += len(actual["words"])
        else:
            assert actual["kind"] == "native"
            target_words += len(actual["words"])
            overlap += min(len(actual["words"]), len(before.get(r, {}).get("words", [])))
    assert len(raw) == 2*(len(plan["controls"])+len(plan["queries"]))+2 and raw[-1]["kind"] == "complete"
    assert refs[16145]["words"] == [198, 0] and refs[16145]["cap"] == 405
    assert (target_words, overlap, controls) == (237, 24, 4)
    capacity = load(CAPACITY)
    cutoff = load(RULE)["selected"]["cutoff_ns"]
    cells, _ = build_guard()
    totals, immediate, frontiers = Counter(), {}, {}
    for q in (2, 3):
        for scale in (1, 20):
            os = full_window(q, scale)
            guard = {o.row: max(t for _, t in cells[o.depth, min(e for d, e in cells if d == o.depth and e >= o.prompt)])
                     for o in os}
            for tariff in ("dev", "paid", "fresh"):
                p = prices(os, latest if tariff == "fresh" else history, "dev" if tariff == "dev" else "paid")
                key = f"q{q}/x{scale}/{tariff}"
                cap = inputs["capacity"]["panels"][key]
                n = reverse_prefills(os, p)
                assert n == cap["prefill"]["max_success"] == len(cap["prefill"]["witness"])
                by = {o.row: o for o in os}
                t = 0
                seen = set()
                for r, a, b in cap["prefill"]["witness"]:
                    assert r not in seen and a >= max(by[r].release, t) and b == a + p[r] <= by[r].first_due
                    t = b
                    seen.add(r)
                for w, v in cap["worlds"].items():
                    lens = {o.row: outcome(o, refs, w) for o in os}
                    assert lens == numeric(v["lengths"])
                    check_dual(v["interval_certificate"], os, p, lens, refs, tapes, core, profiles["fastest"], {})
                    assert v["upper"] == min(n, v["interval_certificate"]["upper"])
                    t = 0
                    seen = set()
                    for r, a, b, end, words in v["serial_native"]:
                        unit = by[r].depth * core[1] + head[1]
                        assert r not in seen and by[r].release <= a and t <= a and words == lens[r]
                        assert a+p[r] == b <= by[r].first_due and unit <= by[r].gap and end == b + (words-1)*unit
                        seen.add(r)
                        t = end
                    totals["rational_bounds"] += 1
                frontiers[key] = [n, *(cap["worlds"][w]["upper"] for w in ("earliest", "cap"))]
                for policy in ("edf", "dev_edf", "reserve", "reserve_dev"):
                    name = key + "/" + policy
                    cal = Calendar(os, refs, p, core, head, capacity, cutoff, policy)
                    cal.box({}, inputs["post"]["panels"][name])
                    if tariff != "fresh":
                        Calendar(os, before, p, core, head, capacity, cutoff, policy).box({}, inputs["prior"]["panels"][name])
                    if scale == 1:
                        for defer in (False, True):
                            cal = Calendar(os, refs, p, core, head, capacity, cutoff, policy, defer_idle=defer)
                            name2 = f"q{q}/{tariff}/{policy}/" + ("wait" if defer else "immediate")
                            case = inputs["cases"]["panels"][name2]
                            ids = cal.partition(case["partition"], totals)
                            padded, _ = cal.replay({o.row: o.cap for o in os})
                            assert padded["passed"] == case["padded_passed"]
                            assert sorted(c["row"] for c in padded["clients"]) == case["padded_admitted"]
                            if not defer:
                                assert case["partition"]["exhaustive"] and len(ids) == 1
                                immediate[name2] = list(next(iter(ids)))
                    if not policy.startswith("reserve"):
                        continue
                    for ctrl in ("original", "guard", "background"):
                        panel = inputs["controls"]["panels"][name + "/" + ctrl]
                        cal = Calendar(os, refs, p, core, head, capacity, cutoff, policy,
                                       prefill_guard=guard if ctrl == "guard" else None, background_after_miss=ctrl == "background")
                        for w in ("cap", "earliest", "announced"):
                            lens = {o.row: o.cap if w == "announced" else outcome(o, refs, w) for o in os}
                            rec, _ = cal.replay(lens)
                            check_description(rec, panel[w], p, by)
                            totals["full_control_calendars"] += 1
                        if "partition" in panel:
                            cal.partition(panel["partition"], totals)
                if q == 3 and scale == 1 and tariff == "dev":
                    for interval, tree in inputs["cases"]["changed_length"].items():
                        lo, hi = map(int, interval.split("-"))
                        cal = Calendar(os, refs, p, core, head, capacity, cutoff, "reserve")
                        ids = cal.partition(tree, totals, {16145: [lo, hi]})
                        assert tree["exhaustive"] and len(ids) == 1
                        group = next(iter(ids))
                        assert set(group) == {16108, 16142, 16145} | ({16153} if hi <= 4 else {16154} if lo == hi == 5 else set())
                if q == 3 and scale == 1 and tariff == "paid":
                    for r, single in numeric(inputs["controls"]["substitutions"]).items():
                        assert (single["old_ns"], single["new_ns"]) == (p[r], latest[r][0][1])
                        pp = p | {r: single["new_ns"]}
                        cal = Calendar(os, refs, pp, core, head, capacity, cutoff, "reserve_dev")
                        ids = cal.partition(single["partition"], totals)
                        assert single["partition"]["exhaustive"] and len(ids) == 1
                        assert len(next(iter(ids))) == (5 if r == 16114 else 2)
                        record, _ = cal.replay({o.row: outcome(o, refs, "cap") for o in os})
                        check_description(record, single["service"], pp, by)
    complete = sum(v["complete"] for v in refs.values())
    assert (complete, len(refs)-complete, 96-len(refs)) == (24, 13, 59) and len(immediate) == 24
    path_digests = {k + ".json": digest(folder / (k + ".json")) for k in inputs}
    for k in ("plan.json", "native.jsonl", "clock.json", "process.txt"):
        path_digests[k] = digest(native.with_name(k))
    with output.open("x") as f:
        json.dump(dict(native=dict(actual_words=target_words, distinct_new_words=target_words-overlap,
                                   control_words=controls, complete=complete, partial=len(refs)-complete, unseen=96-len(refs)),
                       verified=totals, identified_raw_immediate=immediate,
                       prefill_and_free_future_upper_by_price=frontiers, inputs=path_digests), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "native", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    main(args.folder, args.native, args.output)
