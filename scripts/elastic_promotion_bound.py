"""Price shallow-to-deep prefix promotion on timestamped production block traces."""

import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path


BLOCK = 512
SHALLOW, DEEP = 4, 8
REVISION = "da2d74d84b67acff423d0633115fa7b3d051e8d8"
SOURCES = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
}


@dataclass(frozen=True)
class Request:
    index: int
    clock: int
    length: int
    output: int
    depth: int
    path: tuple


def load_trace(directory, name):
    raw = (directory / (name + "_trace.jsonl")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCES[name]:
        raise ValueError("unexpected Mooncake release")
    nodes = {}
    requests = []
    for index, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        length, output, clock = row["input_length"], row["output_length"], row["timestamp"]
        blocks = row["hash_ids"]
        if (length <= 0 or output < 0 or len(blocks) != (length + BLOCK - 1) // BLOCK
                or (requests and clock < requests[-1].clock)):
            raise ValueError("invalid request shape or arrival order")
        path = []
        parent = 0
        for block_hash in blocks[:length // BLOCK]:
            parent = nodes.setdefault((parent, block_hash), len(nodes) + 1)
            path.append(parent)
        digest = hashlib.sha256(f"E208/{name}/{index}".encode()).digest()
        depth = SHALLOW if digest[0] % 2 == 0 else DEEP
        requests.append(Request(index, clock, length, output, depth, tuple(path)))
    return requests


class PrefixCache:
    """A prefix-closed LRU. Every ancestor is touched after all its descendants."""

    def __init__(self, capacity, block_bytes):
        self.capacity = capacity
        self.weight = block_bytes
        self.entries = OrderedDict()
        self.used = self.peak = self.evicted = 0

    def lookup(self, req):
        shallow = deep = 0
        promotion_leads = []
        for node in req.path:
            entry = self.entries.get(node)
            if entry is None:
                break
            depth, first_ms = entry
            shallow += 1
            if depth == DEEP:
                if shallow != deep + 1:
                    raise ValueError("deep KV lost a required ancestor")
                deep += 1
            elif req.depth == DEEP:
                promotion_leads.append(req.clock - first_ms)
        return shallow, deep, promotion_leads

    def touch(self, path):
        for node in reversed(path):
            if node in self.entries:
                self.entries.move_to_end(node)

    def retain(self, req, target):
        for node in reversed(req.path):
            previous = self.entries.pop(node, None)
            if previous is None:
                depth, first_ms = target, req.clock
                self.used += self.weight[depth]
            else:
                previous_depth, first_ms = previous
                depth = max(target, previous_depth)
                self.used += self.weight[depth] - self.weight[previous_depth]
            self.entries[node] = (depth, first_ms)
        if self.capacity is not None:
            while self.used > self.capacity:
                _, (depth, _) = self.entries.popitem(last=False)
                self.used -= self.weight[depth]
                self.evicted += 1
        self.peak = max(self.peak, self.used)


def cost(req, shallow_positions, deep_positions):
    work = SHALLOW * (req.length - shallow_positions)
    if req.depth == DEEP:
        work += (DEEP - SHALLOW) * (req.length - deep_positions)
    return work


def ratio(total, removable):
    return total / (total - removable) if total > removable else None


def named_panel(rows, cap, weights, witnesses=None):
    lazy, eager = PrefixCache(cap, weights), PrefixCache(cap, weights)
    total = Counter()
    delays = Counter()
    for req in rows:
        s, h, leads = lazy.lookup(req)
        ready = len(leads) - leads.count(0)
        work = cost(req, BLOCK * s, BLOCK * h)
        free = (DEEP - SHALLOW) * BLOCK
        total["lazy_foreground"] += work
        total["promotable_same_or_earlier_clock"] += free * len(leads)
        total["promotable_strictly_earlier_clock"] += free * ready
        total["deep_offers_with_past_promotion"] += int(ready > 0)
        total["deep_offers"] += int(req.depth == DEEP)
        # Matched cache image; this comparison explicitly recomputes missing shallow visits.
        total["no_boundary_recompute"] += work + SHALLOW * BLOCK * len(leads)
        for elapsed in leads:
            label = ("same" if elapsed == 0 else "under_1s" if elapsed < 1000 else
                     "1s_to_10s" if elapsed < 10000 else "10s_or_more")
            delays[label] += 1
        es, eh, _ = eager.lookup(req)
        eager_work = cost(req, BLOCK * es, BLOCK * eh)
        extra = free * (len(req.path) - eh) if req.depth == SHALLOW else 0
        total["eager_foreground"] += eager_work
        total["eager_early_work"] += extra
        if witnesses is not None:
            witnesses.append([req.index, req.clock, req.length, req.output, req.depth, s, h,
                              len(leads), ready, work, es, eh, eager_work, extra])
        lazy.retain(req, req.depth)
        eager.retain(req, DEEP)
    total["eager_all_work"] = total["eager_foreground"] + total["eager_early_work"]
    return dict(cap_bytes=cap, requests=len(rows), visits=dict(total),
                strict_lead_work_ceiling=ratio(total["lazy_foreground"],
                                               total["promotable_strictly_earlier_clock"]),
                waive_even_same_clock=ratio(total["lazy_foreground"],
                                            total["promotable_same_or_earlier_clock"]),
                lead_ms_by_block=dict(delays),
                lazy_peak_bytes=lazy.peak, eager_peak_bytes=eager.peak,
                lazy_evictions=lazy.evicted, eager_evictions=eager.evicted)


class EarlierPrompts:
    def __init__(self, block_size=BLOCK):
        self.block_size = block_size
        self.longest_input = {}
        self.terminal_extent = {}

    def upper(self, path, req):
        matching = 0
        for i, node in enumerate(path[1:], 1):
            if node not in self.longest_input:
                break
            matching = i
        # A differing full block shares at most BLOCK-1 tokens. An earlier
        # source ending inside this prefix could extend through its own output.
        tail = min(req.length, self.longest_input.get(path[matching], 0),
                   self.block_size * matching + self.block_size - 1)
        extent = max(self.terminal_extent.get(node, 0) for node in path)
        return tail, min(req.length, max(tail, extent))

    def add(self, path, req):
        for node in path:
            self.longest_input[node] = max(self.longest_input.get(node, 0), req.length)
        end = path[-1]
        self.terminal_extent[end] = max(self.terminal_extent.get(end, 0), req.length + req.output)


def anonymous_envelope(rows):
    earlier, shallow_sources = EarlierPrompts(), EarlierPrompts()
    deep_nodes = set()
    totals = {mode: Counter() for mode in ("unpublished_block_tails", "also_unpublished_outputs")}
    for req in rows:
        path = (0, *req.path)
        h_floor = BLOCK * sum(node in deep_nodes for node in req.path)
        for mode, s, shallow in zip(totals, earlier.upper(path, req),
                                     shallow_sources.upper(path, req), strict=True):
            if not h_floor <= s <= req.length:
                raise ValueError("inconsistent prefix-length relaxation")
            totals[mode]["optimistic_unavoidable"] += req.depth * (req.length - s)
            if req.depth == DEEP:
                totals[mode]["optimistic_removable"] += (DEEP - SHALLOW) * max(0, shallow - h_floor)
        earlier.add(path, req)
        if req.depth == DEEP:
            deep_nodes.update(req.path)
        else:
            shallow_sources.add(path, req)
    return {mode: dict(**count, upper=1 + count["optimistic_removable"] / count["optimistic_unavoidable"])
            for mode, count in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "capacity", "report", "witnesses"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = args.capacity.read_bytes()
    geometry = json.loads(raw)["models"]["ouro"]
    weights = {r["depth"]: BLOCK * (r["full_kv_bytes_per_position"]
                                    + (4096 if r["depth"] == SHALLOW else 0)) for r in geometry}
    if set(weights) != {SHALLOW, DEEP} or args.report.exists() or args.witnesses.exists():
        raise ValueError("unexpected geometry or occupied output")
    observations = []
    panels = []
    for name in SOURCES:
        trace = load_trace(args.directory, name)
        for scope in ("capacity4096", "full_trace"):
            rows = [r for r in trace if scope == "full_trace" or r.length + r.output <= 4096]
            primary = [] if scope == "capacity4096" else None
            finite = named_panel(rows, 8 * 2**30, weights, primary)
            if primary is not None:
                observations.extend([name, *row] for row in primary)
            panels.append(dict(trace=name, scope=scope, offered=len(trace), included=len(rows),
                               distinct_clocks=len({r.clock for r in rows}), span_ms=rows[-1].clock-rows[0].clock,
                               finite=finite, unlimited=named_panel(rows, None, weights),
                               unlimited_anonymous_bounds=anonymous_envelope(rows)))
    with args.witnesses.open("xb") as raw_out:
        with gzip.GzipFile(fileobj=raw_out, filename="", mode="wb", mtime=0) as out:
            for row in observations:
                out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    report = dict(revision=REVISION, sources=SOURCES, geometry_sha256=hashlib.sha256(raw).hexdigest(),
                  bytes_per_named_block=weights, panels=panels,
                  witness_columns=["trace", "source_row", "arrival_ms", "input", "output", "depth",
                                   "lazy_shallow_hit_blocks", "lazy_deep_hit_blocks", "promotion_blocks",
                                   "earlier_clock_promotion_blocks", "lazy_foreground", "eager_shallow_hits",
                                   "eager_deep_hits", "eager_foreground", "eager_extra"],
                  witness_sha256=hashlib.sha256(args.witnesses.read_bytes()).hexdigest())
    with args.report.open("x") as out:
        json.dump(report, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
