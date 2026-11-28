"""Determine native prefixes sufficient to identify ordinary SLO membership on a whole arrival window."""

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest
from elastic_arrival_schedule import RULE
from elastic_whole_inputs import CAPACITY, data, full_window, outcome, prices
from elastic_whole_reserve import QUANTUM, run


POLICIES = ("reserve_dev", "reserve", "dev_edf", "edf")
BUFFER = 32


def first_violation(ready, offer):
    """The first unreachable token, with the initial or buffer-forced publication that proves it."""
    absolute = offer.first_due
    origin = 0
    for index, time in enumerate(ready):
        deadline = absolute + index * offer.gap
        if time > deadline:
            return dict(word=index + 1, ready_ns=time, latest_ns=deadline, forced_by_word=origin)
        if index + 1 >= BUFFER:
            # On this arrival at most BUFFER-1 ready tokens may remain unpublished.
            # At least (index+2-BUFFER) words have been delivered by this time.
            forced_index = index + 1 - BUFFER
            candidate = time - forced_index * offer.gap
            if candidate < absolute:
                absolute, origin = candidate, index + 1
    return None


def readiness(actions, by_row, core, head):
    ready, visits = {}, Counter()
    for kind, start, end, selection in actions:
        if kind == "prefill":
            ready[selection] = [end]
            continue
        emitted = 0
        for row in selection:
            visits[row] += QUANTUM
            if visits[row] % by_row[row].depth == 0:
                ready[row].append(end)
                emitted += 1
        assert end - start == QUANTUM * core[len(selection)] + head[emitted]
    return ready


def certificate(offers, refs, prefill, core, head, policy, capacity, cutoff, *, domains=None, defer_idle=False,
                prefill_guard=None, background_after_miss=False):
    by_row = {offer.row: offer for offer in offers}
    domains = domains or {}
    intervals = {o.row: domains.get(o.row, (outcome(o, refs, "earliest"), outcome(o, refs, "cap")))
                 for o in offers}
    lengths = {row: high for row, (_, high) in intervals.items()}
    rec = run(offers, lengths, prefill, core, head, policy, capacity, cutoff, defer_idle=defer_idle,
              prefill_guard=prefill_guard, background_after_miss=background_after_miss)
    ready = readiness(rec["actions"], by_row, core, head)
    admitted = set(ready)
    violations = {}
    for row, times in ready.items():
        fail = first_violation(times, by_row[row])
        assert (fail is None) == (row in rec["passed"])
        if fail:
            violations[row] = fail

    # At this time every member has entered, and no remaining offer is admissible,
    # even if all service work from here on costs zero.
    cutoff_used = policy in ("reserve_dev", "dev_edf")
    last_possible = max((o.first_due - o.estimate + 1 for o in offers if o.row not in admitted
                         and (not cutoff_used or o.announced_work <= cutoff)), default=0)
    last_prefill = max((t[0] for t in ready.values()), default=0)
    boundary = max(last_possible, last_prefill, *(v["ready_ns"] for v in violations.values()))
    needed, covered, missing = {}, {}, {}
    for row, times in ready.items():
        if row not in domains and row in refs and refs[row]["complete"]:
            continue
        # A completion at the boundary cannot undo the preceding dispatch. If a
        # request survives cap-1 draws its length is already known to equal the cap.
        lower, upper = intervals[row]
        count = min(upper - 1, bisect_left(times, boundary))
        needed[row] = count
        covered[row] = lower - 1
        if count > covered[row]:
            missing[row] = count
    return dict(admitted=sorted(admitted), passed=sorted(rec["passed"]), failures=violations,
                declined_latest_start_plus_one_ns=last_possible, last_prefill_end_ns=last_prefill,
                proof_boundary_ns=boundary, non_eos_required=needed, observed_prefix=covered,
                missing=missing, identified=not missing)


def read_native(path, refs, observed):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    setup = records[0]
    manifest = json.loads(MANIFEST.read_bytes())
    assert setup["kind"] == "setup" and setup["manifest_sha256"] == digest(MANIFEST)
    assert setup["token_cache_sha256"] == manifest["token_cache_sha256"]
    assert setup["model_revision"] == "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
    assert setup["model_weight_sha256"] == "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
    row_index = {o["row"]: o for o in manifest["requests"]}
    fresh = {}
    for rec in records:
        if rec["kind"] != "native":
            continue
        row, words = rec["row"], rec["words"]
        spec = row_index[row]
        cap = spec["output_budget"]
        assert row not in fresh and rec["seed"] == spec["seed"] and rec["mode"] == spec["mode"]
        assert rec["depth"] == spec["ouro_depth"] and rec["token_sha256"] == spec["models"]["ouro"]["sha256"]
        assert rec["eos"] == [0] and 0 not in words[:-1] and 0 < len(words) <= cap
        assert len(words) == rec["limit"] or words[-1] == 0
        assert rec["ttft_ns"] > 0 and len(rec["itl_ns"]) == len(words) - 1
        if row in refs:
            old = refs[row]["words"]
            n = min(len(old), len(words))
            assert words[:n] == old[:n]
        if row not in refs or len(words) >= len(refs[row]["words"]):
            refs[row] = dict(words=words, complete=words[-1] == 0 or len(words) == cap,
                             cap=cap, depth=rec["depth"], prompt_length=rec["length"])
        fresh[row] = [(str(path), rec["ttft_ns"])]
    return {**observed, **fresh}, fresh


def main(output, native):
    refs, _, core, head, _, observed, sources = data()
    assert all(a <= b for tariff in (core, head) for a, b in zip(tariff, tariff[1:]))
    fresh_prices = observed
    if native:
        fresh_prices, _ = read_native(native, refs, observed)
        sources[str(native)] = digest(native)
    capacity = json.loads(CAPACITY.read_bytes())
    cutoff = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    panels = {}
    for quarter in (2, 3):
        for scale in (1, 20):
            offers = full_window(quarter, scale)
            for tag in (("dev", "paid", "fresh") if native else ("dev", "paid")):
                prefill = prices(offers, fresh_prices if tag == "fresh" else observed,
                                 "dev" if tag == "dev" else "paid")
                for policy in POLICIES:
                    key = f"q{quarter}/x{scale}/{tag}/{policy}"
                    panels[key] = certificate(offers, refs, prefill, core, head, policy, capacity, cutoff)
    with output.open("x") as handle:
        json.dump(dict(sources=sources, panels=panels, buffer=BUFFER,
                       scope="Cap-path non-EOS suffix certificate, conditional on fixed first-token prices, "
                             "native menu and ordinary admission. An early observed EOS changes the path and "
                             "requires recomputation. Fresh prices are single-sample sensitivities."),
                  handle, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    main(args.output, args.native)
