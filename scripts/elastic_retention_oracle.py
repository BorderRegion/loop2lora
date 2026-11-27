"""Certify the maximum work credit from retained prefix planes under arbitrary replacement."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import heapq
from itertools import accumulate, groupby
import json
from pathlib import Path

from elastic_promotion_bound import BLOCK, DEEP, SHALLOW, SOURCES, load_trace


@dataclass
class Edge:
    end: int
    reverse: int
    remaining: int
    cost: int


@dataclass(frozen=True)
class Metric:
    linear: int | None = None

    def prefix(self, n):
        if self.linear is None:
            return n
        return self.linear * n + n * (n + 1) // 2

    def block(self, level):
        end = BLOCK * level
        return SHALLOW * (self.prefix(end) - self.prefix(end - BLOCK))

    @property
    def unit(self):
        return SHALLOW * BLOCK if self.linear is None else SHALLOW * BLOCK // 2


def optimal_intervals(length, intervals, slots):
    """Choose at most slots overlapping intervals, sending that many paths through time."""
    graph = [[] for _ in range(length)]
    original = {}

    def add(start, end, capacity, cost):
        forward = Edge(end, len(graph[end]), capacity, cost)
        reverse = Edge(start, len(graph[start]), 0, -cost)
        graph[start].append(forward)
        graph[end].append(reverse)
        return forward

    for t in range(length - 1):
        add(t, t + 1, slots + 1, 0)
    for (start, end, weight), copies in sorted(intervals.items()):
        original[start, end, weight] = add(start, end, copies, -weight)
    potential = [0] * length
    for start, edges in enumerate(graph):
        for edge in edges:
            if edge.remaining:
                potential[edge.end] = min(potential[edge.end], potential[start] + edge.cost)
    sent = 0
    while sent < slots:
        distance = [None] * length
        parent = [None] * length
        distance[0] = 0
        queue = [(0, 0)]
        while queue:
            at, start = heapq.heappop(queue)
            if at != distance[start]:
                continue
            for index, edge in enumerate(graph[start]):
                if not edge.remaining:
                    continue
                reduced = edge.cost + potential[start] - potential[edge.end]
                if reduced < 0:
                    raise ValueError("invalid shortest-path potential")
                alternative = at + reduced
                if distance[edge.end] is None or alternative < distance[edge.end]:
                    distance[edge.end] = alternative
                    parent[edge.end] = (start, index)
                    heapq.heappush(queue, (alternative, edge.end))
        potential = [a + b for a, b in zip(potential, distance, strict=True)]
        path = []
        dest = length - 1
        while dest:
            start, index = parent[dest]
            edge = graph[start][index]
            path.append(edge)
            dest = start
        amount = min(slots - sent, *(e.remaining for e in path))
        for edge in path:
            edge.remaining -= amount
            graph[edge.end][edge.reverse].remaining += amount
        sent += amount
    selected = [[*key, copies - original[key].remaining] for key, copies in sorted(intervals.items())
                if copies > original[key].remaining]
    prices = [[t, a - b] for t, (a, b) in enumerate(zip(potential, potential[1:])) if a != b]
    certificate = dict(prices=prices, chosen=selected)
    return check(length, intervals, slots, certificate), certificate


def check(length, intervals, slots, cert):
    gap_price = [0] * (length - 1)
    for t, price in cert["prices"]:
        if not 0 <= t < length - 1 or price < 0 or gap_price[t]:
            raise ValueError("invalid dual gap price")
        gap_price[t] = price
    integral = list(accumulate(gap_price, initial=0))
    upper = slots * integral[-1]
    for (a, b, w), count in intervals.items():
        upper += count * max(0, w - (integral[b] - integral[a]))
    used = Counter()
    occupancy = [0] * length
    value = 0
    for a, b, w, count in cert["chosen"]:
        if count < 1:
            raise ValueError("empty chosen interval")
        used[a, b, w] += count
        if used[a, b, w] > intervals[a, b, w]:
            raise ValueError("used a non-existent interval")
        occupancy[a] += count
        occupancy[b] -= count
        value += w * count
    if max(accumulate(occupancy), default=0) > slots or value != upper:
        raise ValueError("interval certificate failed primal/dual equality")
    return upper


def prepare(rows, grouped, slots, metric):
    batches = (group for _, group in groupby(rows, key=lambda r: r.clock)) if grouped else ([r] for r in rows)
    previous = {"planes": {}, "free_depth": {}}
    intervals = {key: Counter() for key in previous}
    frequency, latest, parents, levels, discovery = Counter(), {}, {}, {}, {}
    resident = set()
    cold = paid = direct = peak = 0
    events = 0
    for t, group in enumerate(batches):
        demand = Counter()
        tails = 0
        for req in group:
            direct += req.depth * metric.prefix(req.length)
            tails += req.depth * (metric.prefix(req.length) - metric.prefix(len(req.path) * BLOCK))
            parent = 0
            for level, node in enumerate(req.path, 1):
                parents[node], levels[node] = parent, level
                discovery.setdefault(node, len(discovery))
                demand[node, 0] += 1
                if req.depth == DEEP:
                    demand[node, 1] += 1
                parent = node
        cold += tails + sum(metric.block(levels[node]) for node, _ in demand)
        paid += tails + sum(metric.block(levels[node]) for node, _ in demand.keys() - resident)
        block_weights = Counter(node for node, tier in demand)
        for mode, values in (("planes", ((page, 1) for page in demand)), ("free_depth", block_weights.items())):
            last = previous[mode]
            for page, weight in values:
                if page in last:
                    node = page[0] if mode == "planes" else page
                    credit, remainder = divmod(weight * metric.block(levels[node]), metric.unit)
                    if remainder:
                        raise ValueError("inexact interval price normalization")
                    intervals[mode][last[page], t, credit] += 1
                last[page] = t
        frequency.update(demand)
        latest.update(dict.fromkeys(demand, t))
        available = resident | demand.keys()
        keep = sorted(available, key=lambda p: (-frequency[p], -latest[p], levels[p[0]], p[1], discovery[p[0]]))
        resident = set(keep[:slots])
        for node, tier in resident:
            if (tier and (node, 0) not in resident) or (parents[node] and (parents[node], tier) not in resident):
                raise ValueError("online policy retained an unusable descendant")
        peak = max(peak, len(resident))
        events += 1
    return events, intervals, dict(cold=direct, cold_after_same_time_sharing=cold,
                                   online_frequency=paid, peak_online_planes=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "bound", "report", "certificates"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--witnesses", type=Path)
    args = parser.parse_args()
    raw = args.bound.read_bytes()
    previous = json.loads(raw)
    low = previous["bytes_per_named_block"][str(SHALLOW)]
    plane = previous["bytes_per_named_block"][str(DEEP)] // 2
    cap = 8 * 2**30
    slots = cap // plane
    if slots * low > cap or previous["sources"] != SOURCES or args.report.exists() or args.certificates.exists():
        raise ValueError("inconsistent cache geometry, sources or output")
    if bool(args.geometry) != bool(args.witnesses):
        raise ValueError("analytical FLOP prices require the original config and LRU witnesses")
    metric = Metric()
    lru_work = {}
    pricing = dict(name="position_visits")
    if args.geometry:
        geometry = args.geometry.read_bytes()
        digest = hashlib.sha256(geometry).hexdigest()
        config = json.loads(geometry)
        hidden, mid = config["hidden_size"], config["intermediate_size"]
        if (digest != "ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3"
                or config["num_attention_heads"] != config["num_key_value_heads"]
                or config["num_attention_heads"] * config["head_dim"] != hidden
                or set(config["layer_types"]) != {"full_attention"}
                or (4 * hidden + 3 * mid) % 2):
            raise ValueError("unexpected Ouro projections or attention geometry")
        metric = Metric((4 * hidden + 3 * mid) // 2)
        pricing = dict(name="dense_projections_and_causal_QK_AV", config_sha256=digest,
                       linear_term=metric.linear, flops_per_unit=4 * hidden * config["num_hidden_layers"])
        if hashlib.sha256(args.witnesses.read_bytes()).hexdigest() != previous["witness_sha256"]:
            raise ValueError("incorrect physical cache observations")
        counts = Counter()
        with gzip.open(args.witnesses, "rt") as source:
            for line in source:
                name, _, _, length, _, depth, s, h, *_ = json.loads(line)
                counts[name] += SHALLOW * (metric.prefix(length) - metric.prefix(BLOCK * s))
                if depth == DEEP:
                    counts[name] += (DEEP - SHALLOW) * (metric.prefix(length) - metric.prefix(BLOCK * h))
        lru_work = counts
    panels, proofs = [], []
    for name in SOURCES:
        rows = [r for r in load_trace(args.directory, name) if r.length + r.output <= 4096]
        lru = lru_work.get(name) or next(p["finite"]["visits"]["lazy_foreground"] for p in previous["panels"]
                                        if p["scope"] == "capacity4096" and p["trace"] == name)
        for grouped in (False, True):
            size, intervals, work = prepare(rows, grouped, slots, metric)
            base = min(lru, work["online_frequency"])
            work["ordinary_sequential_lru"] = lru
            work["best_ordinary"] = base
            charged = work["cold_after_same_time_sharing"]
            bounds = {}
            for mode, items in intervals.items():
                saving, cert = optimal_intervals(size, items, slots)
                floor = charged - metric.unit * saving
                if not 0 < floor <= work["online_frequency"]:
                    raise ValueError("offline bound excluded feasible ordinary frequency policy")
                bounds[mode] = dict(optimal_hit_units=saving, work_floor=floor,
                                    ordinary_over_floor=base / floor)
                proofs.append(dict(trace=name, same_timestamp_grouped=grouped, mode=mode,
                                   ticks=size, intervals=sum(items.values()), **cert))
            panels.append(dict(trace=name, same_timestamp_grouped=grouped, ticks=size,
                               requests=len(rows), work=work, bounds=bounds))
    with args.certificates.open("xb") as raw_out:
        with gzip.GzipFile(fileobj=raw_out, filename="", mode="wb", mtime=0) as out:
            out.write((json.dumps(proofs, separators=(",", ":")) + "\n").encode())
    with args.report.open("x") as out:
        json.dump(dict(source_sha256=hashlib.sha256(raw).hexdigest(), pricing=pricing,
                       interval_weight_unit=metric.unit, capacity_bytes=cap,
                       plane_bytes=plane, slots=slots, panels=panels,
                       certificates_sha256=hashlib.sha256(args.certificates.read_bytes()).hexdigest()),
                  out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
