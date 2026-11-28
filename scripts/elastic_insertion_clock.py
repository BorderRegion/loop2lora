"""Price a new exclusive prefill at every cut of a complete native service calendar."""
import argparse
from dataclasses import dataclass
from heapq import heappop, heappush
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_arrival_schedule import RULE
from elastic_stopping_windows import read_native
from elastic_whole_audit import public_clock
from elastic_whole_inputs import CAPACITY, data, full_window, prices
from elastic_whole_reserve import run


PRIOR_STAGE = Path("evidence/223")
NATIVE = PRIOR_STAGE / "native.jsonl"
PANELS = {"q3/history": (3, "paid", "reserve_dev", False, True),
          "q3/fresh": (3, "fresh", "reserve_dev", False, False),
          "q2/history": (2, "paid", "reserve", True, False)}
INF = 10**24


@dataclass(frozen=True)
class Beat:
    # A prefill has one terminal output. A native decode beat advances each selected stream four loops.
    kind: str
    rows: tuple
    emitted: tuple
    release: int
    begin: int
    end: int


class Panel:
    def __init__(self, name, shared):
        self.refs, self.tapes, self.core, self.head, self.profiles, historical, latest, self.sources = shared
        quarter, tariff, policy, wait, demote = PANELS[name]
        self.name = name
        self.offers = full_window(quarter, 1)
        self.by = {o.row: o for o in self.offers}
        self.pref = prices(self.offers, latest if tariff == "fresh" else historical, "paid")
        self.capacity = json.loads(CAPACITY.read_bytes())
        limits = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
        self.rec = run(self.offers, {o.row: o.cap for o in self.offers}, self.pref, self.core, self.head,
                       policy, self.capacity, limits, defer_idle=wait, background_after_miss=demote)
        if wait:
            ref = json.loads((PRIOR_STAGE/"cases.json").read_bytes())["panels"][f"q{quarter}/{tariff}/{policy}/wait"]
            assert self.rec["passed"] == ref["padded_passed"]
            assert sorted(c["row"] for c in self.rec["clients"]) == ref["padded_admitted"]
        else:
            method = "background" if demote else "original"
            ref = json.loads((PRIOR_STAGE/"controls.json").read_bytes())["panels"][f"q{quarter}/x1/{tariff}/{policy}/{method}"]
            assert self.rec["clients"] == ref["announced"]["clients"]
        self.protected = set(self.rec["passed"])
        self.admitted = {c["row"] for c in self.rec["clients"]}
        self.words = {r: [] for r in self.admitted}
        loops = {r: 0 for r in self.admitted}
        self.beats = []
        for kind, a, b, group in self.rec["actions"]:
            if kind == "prefill":
                rows = output = (group,)
                release = self.by[group].release
                assert b - a == self.pref[group]
            else:
                rows, release = tuple(group), 0
                for r in rows:
                    loops[r] += 4
                output = tuple(r for r in rows if loops[r] % self.by[r].depth == 0)
                assert b-a == 4*self.core[len(rows)] + self.head[len(output)]
            for r in output:
                self.words[r].append(len(self.beats))
            self.beats.append(Beat(kind, rows, output, release, a, b))
        assert all(len(self.words[r]) == self.by[r].cap for r in self.admitted)


def inputs():
    refs, tapes, core, head, profiles, measured, sources = data()
    fresh, _ = read_native(NATIVE, refs, measured)
    for path in (NATIVE, PRIOR_STAGE/"controls.json", PRIOR_STAGE/"cases.json", PRIOR_STAGE/"capacity.json"):
        sources[str(path)] = digest(path)
    return refs, tapes, core, head, profiles, measured, fresh, sources


class TemporalNetwork:
    """Integer difference constraints X[v] - X[u] <= w, with a feasible reference potential."""
    def __init__(self):
        self.values = [0]
        self.edges = [[]]
        self.names = [("origin",)]

    def vertex(self, name, time):
        self.values.append(time)
        self.names.append(name)
        self.edges.append([])
        return len(self.edges)-1

    def bound(self, u, v, w):
        weight = w + self.values[u] - self.values[v]
        assert weight >= 0, (self.names[u], self.names[v], w)
        self.edges[u].append((v, weight))

    def distances(self, source, targets):
        remaining = set(targets)
        costs, queue = {source: 0}, [(0, source)]
        while queue and remaining:
            d, u = heappop(queue)
            if d != costs[u]:
                continue
            remaining.discard(u)
            for v, w in self.edges[u]:
                if d+w < costs.get(v, INF):
                    costs[v] = d+w
                    heappush(queue, (d+w, v))
        return {v: costs[v]+self.values[v]-self.values[source] if v in costs else INF for v in targets}


def clock_graph(panel, fair, spans=None, *, core_discount_ppm=0, per_beat_saving=0):
    graph = TemporalNetwork()
    starts, ends = [], []
    for index, op in enumerate(panel.beats):
        saved = 0
        if op.kind == "core":
            body = op.end-op.begin-panel.head[len(op.emitted)]
            saved = min(body, body*core_discount_ppm//10**6 + per_beat_saving)
        s = graph.vertex(("start", index), op.begin + saved)
        e = graph.vertex(("end", index), op.end)
        graph.bound(s, e, op.end-op.begin-saved)
        graph.bound(e, s, op.begin-op.end+saved)
        graph.bound(s, ends[-1] if ends else 0, 0)
        if op.release:
            graph.bound(s, 0, -op.release)
        starts.append(s)
        ends.append(e)
    drain = graph.vertex(("after",), panel.beats[-1].end)
    graph.bound(drain, ends[-1], 0)
    for client in panel.rec["clients"]:
        r = client["row"]
        if not (client["passed"] or fair):
            continue
        offer = panel.by[r]
        times = [panel.beats[i].end for i in panel.words[r]]
        published, details = public_clock(offer, times)
        assert all(client[k] == v for k, v in details.items())
        count = len(times) if spans is None else spans[r]
        due = offer.first_due if client["passed"] else client["first"]
        gap = offer.gap if client["passed"] else client["max_gap"]
        if not client["passed"] and hasattr(panel, "prior_limits"):
            due, gap = panel.prior_limits[r]
        sent = []
        for j in range(count):
            v = graph.vertex(("send", r, j+1), published[j])
            ready = ends[panel.words[r][j]]
            graph.bound(v, ready, 0)
            if sent:
                graph.bound(v, sent[-1], 0)
                graph.bound(sent[-1], v, gap)
            else:
                graph.bound(0, v, due)
            sent.append(v)
            if len(sent) >= 32:
                graph.bound(ready, sent[-32], 0)
    return graph, [0]+ends, starts+[drain]


def cut_limits(panel, fair, spans=None, **price_changes):
    graph, preceding, following = clock_graph(panel, fair, spans, **price_changes)
    latest = graph.distances(0, following)
    out = []
    for before, after in zip(preceding, following, strict=True):
        dist = graph.distances(before, [0, after])
        out.append([dist[after], -dist[0], latest[after]])
    return out


def opportunity(o, limits, price):
    # Insert start u >= max(previous end, release), finish v <= min(next start, first deadline).
    # Closing the edge v -> u with weight -price is feasible iff it introduces no negative cycle.
    answers = [min(gap, o.first_due-earliest, latest-o.release, o.first_due-o.release)
               for gap, earliest, latest in limits]
    best = max(answers)
    return dict(price_ns=price, max_prefill_ns=best, best_cut=answers.index(best),
                feasible_cuts=[i for i, t in enumerate(answers) if t >= price])


def main(output):
    shared = inputs()
    panels = {}
    for name in PANELS:
        panel = Panel(name, shared)
        variants = {}
        for fair in (False, True):
            limits = cut_limits(panel, fair)
            quotes = {o.row: opportunity(o, limits, panel.pref[o.row]) for o in panel.offers if o.row not in panel.admitted}
            variants["protect_prior_late" if fair else "contract"] = dict(cuts=limits, quotes=quotes)
        missed = {r: dict(earliest_first_ns=panel.by[r].release+panel.pref[r], deadline_ns=panel.by[r].first_due)
                  for r in sorted(panel.admitted-panel.protected)}
        panels[name] = dict(original=panel.rec["clients"], original_beats=len(panel.beats), failures=missed, variants=variants)
    with output.open("x") as f:
        json.dump(dict(sources=shared[-1], panels=panels, infinity=INF,
                       scope="Exact maximum new monolithic prefill at fixed incumbent work order with arbitrary "
                             "retiming and finite 32-token publication. Public-cap incumbent reservations. "
                             "All new decode is granted for free."), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
