"""Price perfect overrides of the fixed shortlist policy on completed generated prefixes."""

import argparse
import json
from pathlib import Path

from logit_direction import digest, read
from prelude_direction import transition


def available(row, regime):
    default = row["candidates"][0]
    if regime == "promote_true":
        words = [default]
        if row["chosen"] != default and row["chosen"] in row["candidates"]:
            words.append(row["chosen"])
    else:
        words = row["candidates"]
    modes = ("probability", "balanced") if regime == "child_and_slots" else ("probability",)
    return [(w, m, int(w != default or m != "probability")) for w in words for m in modes]


def edges(i, n, rows, trace, regime):
    # Same destination and override count have identical future options.
    cheapest = {}
    for word, mode, changed in available(rows[i], regime):
        stop, groups = transition(i, n, word, rows, trace, mode)
        state = (stop, changed)
        choice = (groups, word, mode)
        if state not in cheapest or choice < cheapest[state]:
            cheapest[state] = choice
    return cheapest


def solve(rows, trace, regime, n):
    costs = [{} for _ in range(n + 1)]
    parent = {}
    costs[0][0] = 1  # Cold preparation of this prompt.
    for i in range(n):
        choices = edges(i, n, rows, trace, regime)
        for used, paid in costs[i].items():
            for (stop, changed), (groups, word, mode) in choices.items():
                count = used + changed
                if count not in costs[stop] or paid + groups < costs[stop][count]:
                    costs[stop][count] = paid + groups
                    parent[stop, count] = (i, used, word, mode)
    return costs[n], parent


def enumerate_prefix(rows, trace, regime, n):
    costs = {}

    def visit(i, used, paid):
        if i == n:
            costs[used] = min(costs.get(used, paid), paid)
            return
        for word, mode, changed in available(rows[i], regime):
            stop, groups = transition(i, n, word, rows, trace, mode)
            visit(stop, used + changed, paid + groups)

    visit(0, 0, 1)
    return costs


def witness(rows, trace, parent, count, expected, regime):
    end = len(rows)
    overrides = []
    paid, blocks = 1, 0
    while end:
        i, previous, word, mode = parent[end, count]
        stop, groups = transition(i, len(rows), word, rows, trace, mode)
        changed = (word != rows[i]["candidates"][0] or mode != "probability")
        if stop != end or count - previous != changed or (word, mode, int(changed)) not in available(rows[i], regime):
            raise ValueError("action violates the schedule or the override count")
        if changed:
            overrides.append(dict(position=i, child=word, actual=rows[i]["chosen"], allocation=mode))
        paid += groups
        blocks += 1
        end, count = i, previous
    if paid != expected or count != 0:
        raise ValueError("priced witness differs from optimum")
    return dict(groups=paid, blocks=blocks, overrides=overrides[::-1])


def aggregate(docs, comparator, established_limit, regime):
    # Min-plus convolution assigns an integer number of interventions to each prompt.
    combined = {0: (0, ())}
    for _, _, _, curve, _ in docs:
        following = {}
        for before, (previous_groups, allocation) in combined.items():
            for added, groups in curve.items():
                k = before + added
                plan = (previous_groups + groups, allocation + (added,))
                if k not in following or plan < following[k]:
                    following[k] = plan
        combined = following
    frontier = []
    for k, (groups, allocation) in sorted(combined.items()):
        if not frontier or groups < frontier[-1][1]:
            frontier.append((k, groups))
    if established_limit is not None and frontier[-1][1] != established_limit:
        raise ValueError("unlimited intervention disagrees with E161")
    cutoff = 20 * comparator // 23
    crossing = next(((k, g) for k, g in frontier if g <= cutoff), None)
    proof = {}
    if crossing:
        for (doc, rows, trace, curve, parent), k in zip(docs, combined[crossing[0]][1], strict=True):
            proof[doc] = witness(rows, trace, parent, k, curve[k], regime)
        if sum(len(p["overrides"]) for p in proof.values()) != crossing[0]:
            raise ValueError("pooled witness uses the wrong number of changes")
    return dict(comparator=comparator, group_cutoff=cutoff, best_at_zero=frontier[0][1],
                frontier=frontier, first_at_1_15=crossing, threshold_plans=proof,
                best_groups=frontier[-1][1], max_group_time_for_1_15=comparator / (1.15 * frontier[-1][1]))


def main(args):
    raw, original = read(args.candidates), read(args.trace)
    retention = json.loads(args.retention.read_text())
    reference = json.loads(args.direction.read_text())
    if (retention["raw_sha256"] != digest(args.candidates)
            or retention["trace_sha256"] != digest(args.trace)
            or reference["summary_sha256"] != digest(args.retention)):
        raise ValueError("source measurements differ")
    results = {}
    for regime in ("promote_true", "any_child", "child_and_slots"):
        domains = {}
        for prompt in (r for r in raw if r["kind"] == "prompt"):
            doc = str(prompt["i"])
            rows = [r for r in raw if r["kind"] == "position" and r["i"] == prompt["i"]]
            trace = [r for r in original if r["kind"] == "position" and r["i"] == prompt["i"]]
            curve, parent = solve(rows, trace, regime, len(rows))
            if (curve[0] != retention["per_prompt"][doc]["policies"]["prior"]["probability"]["groups"]
                    or solve(rows, trace, regime, 3)[0] != enumerate_prefix(rows, trace, regime, 3)):
                raise ValueError("ordinary policy or short-prefix enumeration differs")
            item = (doc, rows, trace, curve, parent)
            domains.setdefault(prompt["domain"], []).append(item)
            domains.setdefault("all", []).append(item)
        result = {}
        for domain, docs in domains.items():
            src = reference["domains"][domain]
            bounds = src["groups"]["any"]
            old = {"promote_true": None, "any_child": bounds["probability"], "child_and_slots": bounds["either"]}
            result[domain] = aggregate(docs, src["control"], old[regime], regime)
        results[regime] = result
    data = {name + "_sha256": digest(getattr(args, name))
            for name in ("candidates", "trace", "retention", "direction", "protocol")}
    data.update(revision=retention["revision"], wiki_revision=retention["wiki_revision"], results=results)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("candidates", "trace", "retention", "direction", "protocol"):
        parser.add_argument(field, type=Path)
    print(json.dumps(main(parser.parse_args()), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
