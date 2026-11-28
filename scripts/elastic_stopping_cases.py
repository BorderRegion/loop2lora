"""Partition unknown EOS lengths on raw windows and compare a single ordinary idle-admission control."""

import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_arrival_schedule import RULE
from elastic_stopping_windows import POLICIES, certificate, read_native
from elastic_whole_inputs import CAPACITY, data, full_window, outcome, prices
from elastic_whole_reserve import run


def partition(offers, refs, prefill, core, head, policy, capacity, cutoff, defer, initial=None, limit=96,
              *, prefill_guard=None, background_after_miss=False):
    """Split length boxes only where the longest realization's membership proof requires a read."""
    base = {o.row: (outcome(o, refs, "earliest"), outcome(o, refs, "cap")) for o in offers}
    nodes, examples = [], {}
    queue = [initial or {}]
    while queue and len(nodes) < limit:
        box = queue.pop()
        cert = certificate(offers, refs, prefill, core, head, policy, capacity, cutoff,
                           domains=box, defer_idle=defer, prefill_guard=prefill_guard,
                           background_after_miss=background_after_miss)
        score = tuple(cert["passed"])
        examples.setdefault(score, dict(box=box, admitted=cert["admitted"]))
        node = dict(box=box, boundary=cert["proof_boundary_ns"], admitted=cert["admitted"],
                    passed=score, missing=cert["missing"])
        nodes.append(node)
        if not cert["missing"]:
            continue
        row, split = min(cert["missing"].items(),
                         key=lambda item: (item[1] - box.get(item[0], base[item[0]])[0], item[0]))
        low, high = box.get(row, base[row])
        assert low <= split < high
        node["split"] = [row, split]
        queue.extend([box | {row: (low, split)}, box | {row: (split + 1, high)}])
        if len({len(s) for s in examples}) > 1 and len(nodes) >= 12:
            break
    return dict(exhaustive=not queue, nodes=nodes, pending=queue,
                compatible_examples=[dict(passed=s, **v) for s, v in sorted(examples.items())])


def run_cases(output, native):
    refs, _, core, head, _, observed, sources = data()
    fresh, _ = read_native(native, refs, observed)
    capacity = json.loads(CAPACITY.read_bytes())
    cutoff = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    experiments = {}
    for q in (2, 3):
        offers = full_window(q, 1)
        public_caps = {o.row: o.cap for o in offers}
        for tariff in ("dev", "paid", "fresh"):
            prefill = prices(offers, fresh if tariff == "fresh" else observed, "dev" if tariff == "dev" else "paid")
            for policy in POLICIES:
                for defer in (False, True):
                    key = f"q{q}/{tariff}/{policy}/" + ("wait" if defer else "immediate")
                    parts = partition(offers, refs, prefill, core, head, policy, capacity, cutoff, defer)
                    padded = run(offers, public_caps, prefill, core, head, policy, capacity, cutoff, defer_idle=defer)
                    experiments[key] = dict(partition=parts, padded_passed=padded["passed"],
                                            padded_admitted=sorted(c["row"] for c in padded["clients"]))
    # Keep the observed first word. Vary only the early stop on the conditional
    # native-service clock. All other incomplete streams keep the full archived range.
    offers = full_window(3, 1)
    prefill = prices(offers, observed, "dev")
    row = 16145
    cap = next(o.cap for o in offers if o.row == row)
    assert refs[row]["words"] == [198, 0] and refs[row]["complete"]
    sensitivity = {}
    for lo, hi in [(j, j) for j in range(2, 19)] + [(19, cap)]:
        sensitivity[f"{lo}-{hi}"] = partition(offers, refs, prefill, core, head, "reserve", capacity,
                                               cutoff, False, initial={row: (lo, hi)})
    sources[str(native)] = digest(native)
    with output.open("x") as f:
        json.dump(dict(panels=experiments, changed_length=sensitivity, sources=sources,
                       scope="Complete boxes certify membership for every integer length in them. Each recorded "
                             "longest case is a concrete compatible outcome under the archived length constraints. "
                             "Only changed_length overrides an actually observed termination. Padded service "
                             "keeps the public cap reservation idle after an early EOS."), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run_cases(args.output, args.native)
