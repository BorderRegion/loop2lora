"""Locate the first margin-only change in recorded three-request execution and bill its owners."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from elastic_kv_ownership import Owner, records, replay, save
from elastic_slot_prices import SlotPrices


SOURCE = Path("evidence/207/ouro4-three-slot-competition.jsonl")
PRICES = Path("evidence/207/slot-prices.json")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def interval_status(lower, upper, expiry):
    if expiry is None or upper <= expiry:
        return "still_live"
    if lower > expiry:
        return "already_missed"
    return "unresolved"


def panel(run, reference, audits, depth):
    ticks, clients = run["ticks"], run["clients"]
    owners = {s: Owner(c["row"], depth, c["words"], 0) for s, c in enumerate(clients)}
    physical = replay(owners, ticks, False)
    assert not physical["missing"] and not physical["counts"]["remaining_uncertain_rows"]
    assert set(audits) == {c["row"] for c in clients}
    clocks = [[] for _ in ticks]
    expiry = {}
    rows = {}
    for slot, client in enumerate(clients):
        rid = client["row"]
        ref, audit = reference[rid], audits[rid]
        assert client["words"] == ref["words"] and audit["matched"]
        expected = [dict(output_index=i, word=w, logits_sha=logits, kv_sha=kv)
                    for i, (w, logits, kv) in enumerate(zip(ref["words"][1:], ref["logits"], ref["kv"], strict=True), 1)]
        assert expected == audit["checks"]
        times = client["deliveries_ns"]
        assert times == sorted(times) and 0 <= times[0] <= times[-1] <= run["elapsed_ns"]
        for tick, stamp in zip(owners[slot].publication_ticks, times, strict=True):
            clocks[tick].append(stamp)
        gaps = [end-start for start, end in zip([0, *times[:-1]], times, strict=True)]
        first = next((j for j, gap in enumerate(gaps) if gap > ref["itl_ns"]), None)
        expiry[slot] = None if first is None else ref["itl_ns"] + (times[first-1] if first else 0)
        rows[slot] = dict(row=rid, mode=ref["mode"], itl_budget_ns=ref["itl_ns"],
                          first_delivery_ns=times[0], first_late_output=None if first is None else first+1,
                          first_irreversible_deadline_ns=expiry[slot],
                          later_gaps_over_budget=sum(g > ref["itl_ns"] for g in gaps[1:]),
                          native_verified_successors=len(expected))

    lower, upper = [], [run["elapsed_ns"]] * len(ticks)
    earliest = 0
    for times in clocks:
        lower.append(earliest)
        if times:
            assert min(times) >= earliest
            earliest = max(times)
    latest = run["elapsed_ns"]
    for idx in reversed(range(len(ticks))):
        if clocks[idx]:
            latest = min(clocks[idx])
        upper[idx] = latest
        assert lower[idx] <= latest
    retained = set()
    for slot, owner in owners.items():
        counts = Counter()
        for _, position, visit, tick, _, _ in owner.credit:
            retained.add((slot, visit, position, tick))
            counts[interval_status(lower[tick], upper[tick], expiry[slot])] += 1
        rows[slot]["retained_by_owner_status_at_issue"] = dict(counts)
    bill = physical["counts"]
    assert len(retained) == bill["inherited_visits"]
    summary = dict(block=run["block"], policy=run["policy"], ticks=len(ticks), elapsed_ns=run["elapsed_ns"],
                   capture_ms=run["capture_ms"], dispatch_sha256=digest(ticks), counts=bill, clients=rows,
                   all_intervals_met=sum(d is None for d in expiry.values()))
    return summary, (lower, upper, expiry, retained)


def first_difference(pair, summaries, chronology, prices, reference, depth):
    generic, margin = pair["generic"]["ticks"], pair["margin"]["ticks"]
    idx = next(i for i, (a, b) in enumerate(zip(generic, margin)) if a != b)
    before = generic[:idx]
    g, m = generic[idx], margin[idx]
    assert g["rows"] != m["rows"] and all(t.get("readouts") is not None for t in before)
    heads = Counter(s for t in before for s, d, _, _, _ in t["readouts"] if d == depth-1)
    actions = {}
    for name, tick in (("generic", g), ("margin", m)):
        lower, upper, expiry, retained = chronology[name]
        actions[name] = dict(issue_bounds_ns=[lower[idx], upper[idx]],
                             status={s: interval_status(lower[idx], upper[idx], end) for s, end in expiry.items()},
                             physical_widths=tick["physical_widths"], starts=tick["starts"],
                             optional=tick["allocation"]["optional"], price_ns=tick["allocation"]["estimated_ns"],
                             surviving_optional=[row for row in tick["allocation"]["optional"] if (*row, idx) in retained],
                             removed_by_visit=tick["discarded_visits"])

    # Consider the margin arm at the end of its actual selection, with the other
    # clients' next inputs still untouched. Urgency changes a positive candidate's
    # rank but cannot terminate the loop when that candidate is admissible.
    m_optional = m["allocation"]["optional"]
    clients = [reference[c["row"]] for c in pair["margin"]["clients"]]
    excluded = []
    for s, v, pos in g["allocation"]["optional"]:
        if any(a == s for a, _, _ in m_optional) or pos != heads[s] + 1:
            continue
        assert v == 0 and summaries["generic"]["clients"][s]["mode"] == "greedy"
        parent = [r for t in before for r in t["readouts"] if r[0] == s and r[2] == heads[s]][-1]
        assert parent[3] is not None and parent[3] not in clients[s]["eos"]
        width = len(m["rows"])+1
        histories = len({(a, b) for a, b, _ in m["rows"]} | {(s, v)})
        length = m["allocation"]["length_ceiling"]
        longest = max(clients[a]["length"]+j+1 for a, _, j in [*m["rows"], [s, v, pos]])
        assert prices.length(longest) == length
        price = prices.cost(length, histories, width)
        assert price*100 <= m["allocation"]["base_ns"]*105
        excluded.append(dict(row=summaries["generic"]["clients"][s]["row"], candidate=[s, v, pos],
                             previous_prediction=parent, extra_width=width, independent_histories=histories,
                             price_if_added_ns=price))
    assert len(excluded) == 2 and len({c["row"] for c in excluded}) == 2
    return dict(common_dispatches=idx, common_prefix_sha256=digest(before), published_before=dict(heads),
                roots=g["allocation"]["roots"], base_ns=m["allocation"]["base_ns"],
                first_different_actions=actions, feasible_excluded_before_stop=excluded,
                exact_shallow_margins_in_trace=any("shallow_margins" in t for t in before))


def main(output):
    raw = records(SOURCE)
    setup = raw[0]
    assert setup["kind"] == "setup" and raw[-1]["kind"] == "complete"
    reference = {r["row"]: r for r in raw if r["kind"] == "reference"}
    prices_raw = PRICES.read_bytes()
    assert sha256(prices_raw).hexdigest() == setup["slot_prices_sha256"]
    prices = SlotPrices(json.loads(prices_raw))
    results, comparison = [], []
    for block, order in enumerate(setup["rounds"]):
        runs = {r["policy"]: r for r in raw if r["kind"] == "service" and r["block"] == block}
        assert list(runs) == order
        summaries, chronology = {}, {}
        for policy, run in runs.items():
            audits = {r["row"]: r for r in raw if r["kind"] == "audit" and r["block"] == block and r["policy"] == policy}
            summary, clocks = panel(run, reference, audits, setup["depth"])
            summaries[policy], chronology[policy] = summary, clocks
            results.append(summary)
        comparison.append(first_difference(runs, summaries, chronology, prices, reference, setup["depth"]))
    # Reversing policy order changes host clocks; the emitted work and decisions
    # for each individual strategy repeat exactly on these three requests.
    assert all(len({p["dispatch_sha256"] for p in results if p["policy"] == policy}) == 1 for policy in order)
    save(output/"panels.json", dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(), setup=setup, panels=results))
    save(output/"first-divergence.json", dict(blocks=comparison, clock_unit="ns from closed-decode start"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
