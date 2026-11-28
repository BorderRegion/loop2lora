"""Recompute prefill opportunities using only completion times, eliminating all publication variables."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from elastic_insertion_clock import PANELS, Panel, inputs
from elastic_insertion_prefix import trim
from elastic_insertion_relax import one_loop
from elastic_whole_inputs import outcome


UNBOUNDED = 1 << 55


def completion_distances(panel, fair, fraction=0, rebate=0):
    # Node 0 is the origin. The last, zero-cost dummy operation may start arbitrarily late.
    times = np.array([0, *(op.end for op in panel.beats), panel.beats[-1].end], dtype=np.int64)
    bounds = {}

    def bound(i, j, value):
        key = i, j
        bounds[key] = min(bounds.get(key, UNBOUNDED), int(value))

    durations = []
    for i, op in enumerate(panel.beats, 1):
        cost = op.end - op.begin
        if op.kind == "core":
            body = cost - panel.head[len(op.emitted)]
            cost -= min(body, body * fraction // 10**6 + rebate)
        durations.append(cost)
        bound(i, i - 1, -cost)
        bound(i, 0, -cost - op.release)
    durations.append(0)
    bound(len(times) - 1, len(times) - 2, 0)
    for client in panel.rec["clients"]:
        r = client["row"]
        if not (client["passed"] or fair):
            continue
        due, gap = panel.by[r].first_due, panel.by[r].gap
        if not client["passed"]:
            due, gap = getattr(panel, "prior_limits", {}).get(r, (client["first"], client["max_gap"]))
        words = [t + 1 for t in panel.words[r]]
        for j, later in enumerate(words):
            bound(0, later, due + j * gap)
            for i in range(31, j):
                # At occupation 32 a word must have been sent. Subsequent sends are at most gap apart.
                bound(words[i], later, (j - i + 31) * gap)
    row, col = map(np.asarray, zip(*bounds))
    costs = np.array(list(bounds.values())) + times[row] - times[col]
    assert np.all(costs >= 0)
    graph = csr_matrix((costs, (row, col)), shape=(len(times), len(times)))
    raw = dijkstra(graph, directed=True)
    raw += times[None, :] - times[:, None]
    finite = np.isfinite(raw)
    assert np.max(np.abs(raw[finite])) < 2**53 and np.all(raw[finite] == np.floor(raw[finite]))
    dist = np.where(finite, raw, UNBOUNDED).astype(np.int64)
    next_cost = np.asarray(durations)
    # Columns are the starts immediately after each possible cut, rows the preceding ends.
    gap = np.where(finite[:-1, 1:], dist[:-1, 1:] - next_cost, UNBOUNDED)
    earliest = -dist[:-1, 0]
    latest = gap[0]
    return gap, earliest, latest, np.cumsum([0, *durations[:-1]], dtype=np.int64)


def check_quotes(panel, fair, archived, primary=None):
    separation, early, late, work = completion_distances(panel, fair)
    candidates = [o for o in panel.offers if o.row not in panel.admitted]
    n = int(np.count_nonzero(early <= max(o.first_due for o in candidates)))
    assert np.all(early[n:] > max(o.first_due for o in candidates))
    lhs, rhs = np.triu_indices(n)
    diag = separation.diagonal()
    examples = []
    for o in candidates:
        r = o.row
        rec = archived[str(r)]
        price = panel.pref[r]
        due, release = o.first_due, o.release
        contiguous = np.minimum(np.minimum(diag, due - early), np.minimum(late - release, due - release))
        good = np.flatnonzero(contiguous >= price).tolist()
        assert good == rec["contiguous_cuts"] and int(contiguous.max()) == rec["max_contiguous_ns"]
        if primary is not None:
            base = primary[str(r)]
            assert (good, int(contiguous.max()), int(contiguous.argmax())) == (
                base["feasible_cuts"], base["max_prefill_ns"], base["best_cut"])
        valid = (late[lhs] >= release) & (early[rhs] <= due) & (separation[rhs, lhs] >= release - due)
        capacities = np.minimum(np.minimum(separation[lhs, rhs], due - early[lhs]),
                                np.minimum(late[rhs] - release, due - release)) - (work[rhs] - work[lhs])
        best = int(capacities[valid].max()) if np.any(valid) else None
        assert best == rec["max_fluid_ns"]
        if best is not None:
            i, j = rec["first_cut"], rec["last_cut"]
            match = np.flatnonzero((lhs == i) & (rhs == j))
            assert len(match) == 1 and valid[match[0]] and capacities[match[0]] == best
            if panel.name == "q3/history" and r == 16150 and not fair:
                tight = []
                for old in sorted(panel.protected):
                    offer = panel.by[old]
                    for step, cut in enumerate(panel.words[old]):
                        if cut >= j and offer.first_due + step * offer.gap - (work[cut+1] - work[j]) == late[j]:
                            tight.append([old,step+1])
                examples.append(dict(row=r, first_cut=i, last_cut=j, earliest_before_ns=int(early[i]),
                                     latest_after_ns=int(late[j]), deadline_word=tight, price_ns=price,
                                     available_ns=best, shortfall_ns=price-best))
    return len(candidates), examples


def check_price(panel, fair, rec, name):
    limit = rec["minimum"]
    max_rebate = max(b.end - b.begin for b in panel.beats if b.kind == "core")
    values = [10**6 if name == "fraction" else max_rebate] if limit is None else [limit]
    if limit and limit > 0:
        values.append(limit-1)
    for amount in values:
        d, early, late, _ = completion_distances(panel, fair, **{name:amount})
        possible = []
        for o in panel.offers:
            avail = np.minimum(np.minimum(d.diagonal(), o.first_due - early),
                               np.minimum(late - o.release, o.first_due - o.release))
            if o.row not in panel.admitted and np.any(avail >= panel.pref[o.row]):
                possible.append(o.row)
        expected = sorted(map(int, rec["accepted"])) if amount == limit else []
        assert sorted(possible) == expected
    return len(values)


def main(base, output):
    archive = {k:json.loads((base / (k+".json")).read_bytes())["panels"] for k in ("clock","relax","prefix")}
    shared = inputs()
    counts = {}
    for name in PANELS:
        p = Panel(name,shared)
        short = trim(p,{r:outcome(p.by[r],p.refs,"earliest") for r in p.admitted})
        for keep, fair in (("contract",False),("protect_prior_late",True)):
            raw = archive["relax"][name][keep]
            slots = archive["clock"][name]["variants"][keep]["quotes"]
            summary = {}
            for label, panel, target, mono in (
                ("original",p,raw["four"],slots), ("one_loop",one_loop(p),raw["loop"],None),
                ("earliest_one_loop",one_loop(short),archive["prefix"][name]["modes"][keep],None)):
                n, facts = check_quotes(panel, fair, target, mono)
                summary[label] = dict(candidate_quotes=n, critical=facts)
            for attr, option in (("earlier_core_fraction","fraction"),("earlier_core_ns","rebate")):
                summary[attr] = check_price(p,fair,raw[attr],option)
            counts[name+"/"+keep] = summary
    with output.open("x") as f:
        json.dump(dict(panels=counts,method="Independent completion graph, finite-buffer elimination, all cut pairs and one-unit price neighbours."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.base,args.output)
