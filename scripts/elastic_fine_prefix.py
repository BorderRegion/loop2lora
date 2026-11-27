"""Audit 16-token depth-upgrade opportunities with distinct arrival and publication clocks."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import struct
import subprocess

from elastic_promotion_bound import DEEP, SHALLOW, EarlierPrompts, PrefixCache, cost, ratio
from elastic_retention_oracle import Metric


SIZE = 16
WARM = 1024
COUNT = 4096
RECORD = struct.Struct("<qqqqqIIIiiii")
SOURCES = {
    "freeinference": ("a2513c87483eaa9d30f54cf778f2c72e5092cc4be7ead1b170ed5a374fac4659",
                      "39f75bbba1ce912546517802719ef7742d0db7fa53dcbc66681bba090aa5d1f7", 75971550),
    "chutes": ("a3f2dc68fc9fadbc3d60022ed6ac6fde10b70f1ab4a6f3990e63572a6a3ff99b",
               "da57f89c74db817c121d24d3d6e4bc415eb7dd54aa72548c6971a991bd99970b", 232300659),
}


@dataclass(frozen=True)
class Call:
    index: int
    clock: int
    finish: int
    length: int
    output: int
    session: int
    path: tuple
    depth: int = 0


def load(directory, name):
    path = directory / (name + ".first4m.zst")
    if path.stat().st_size != 4 * 2**20 or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES[name][0]:
        raise ValueError("unexpected pinned file range")
    calls, nodes, excluded = [], {}, Counter()
    digest = hashlib.sha256()
    with subprocess.Popen(["zstd", "-qdc", str(path)], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        stream = proc.stdout
        try:
            header = stream.read(8192)
            magic = 0x6c63700000000001
            if (len(header) != 8192 or struct.unpack_from("<QQ", header) != (magic, 1)
                    or struct.unpack_from("<Q", header, 8184)[0] != magic
                    or struct.unpack_from("<q", header, 88)[0] != SIZE
                    or struct.unpack_from("<q", header, 24)[0] < COUNT):
                raise ValueError("unsupported LCP header")
            digest.update(header)
            previous = -1
            for i in range(COUNT):
                raw = stream.read(RECORD.size)
                if len(raw) != RECORD.size:
                    raise ValueError("range cannot supply registered record count")
                start, finish, _, _, _, session, _, n, length, output, _, _ = RECORD.unpack(raw)
                data = stream.read(16 * n)
                digest.update(raw)
                digest.update(data)
                if (len(data) != 16 * n or finish < previous or start > finish or start < 0
                        or length < 0 or (length + SIZE - 1) // SIZE != n):
                    raise ValueError("inconsistent published clock or block layout")
                previous = finish
                if output < 0 or length + output > 4096:
                    reason = "unknown_output" if output < 0 else "over_context"
                    excluded["warm_" + reason if i < WARM else "score_" + reason] += 1
                    continue
                parent = 0
                block_path = []
                for j in range(length // SIZE):
                    block = struct.unpack_from("<Q", data, 16 * j)[0]
                    parent = nodes.setdefault((parent, block), len(nodes) + 1)
                    block_path.append(parent)
                calls.append(Call(i, start, finish, length, output, session, tuple(block_path)))
        finally:
            stream.close()
    return calls, dict(decoded_sha256=digest.hexdigest(), complete_records=COUNT, excluded=dict(excluded),
                       warm_eligible=sum(r.index < WARM for r in calls), score_eligible=sum(r.index >= WARM for r in calls))


def depth_for(name, req, sticky):
    key = f"session/{req.session}" if sticky and req.session else str(req.index)
    return (SHALLOW, DEEP)[hashlib.sha256(f"E209/{name}/{key}".encode()).digest()[0] % 2]


def match(path, nodes):
    return next((i for i, node in enumerate(path) if node not in nodes), len(path))


class HotPlanes:
    """Online LFU with a charged shallow boundary available even after a deep plane is evicted."""

    def __init__(self, weights):
        self.bytes = [weights[SHALLOW], (weights[DEEP] // 2)]
        self.resident = set()
        self.count, self.last, self.level, self.discovery = Counter(), {}, {}, {}
        self.peak = 0

    def arrive(self, req):
        hits = [0, 0]
        for i, node in enumerate(req.path, 1):
            self.level[node] = i
            self.discovery.setdefault(node, len(self.discovery))
            for tier in range(req.depth // SHALLOW):
                page = (node, tier)
                self.count[page] += 1
                self.last[page] = req.clock
            for tier in range(2):
                if (node, tier) in self.resident:
                    if hits[tier] != i - 1:
                        raise ValueError("invalid cached ancestor")
                    hits[tier] = i
        return hits

    def publish(self, req):
        available = self.resident | {(node, tier) for node in req.path for tier in range(req.depth // SHALLOW)}
        order = sorted(available, key=lambda p: (-self.count[p], -self.last[p], self.level[p[0]],
                                                 p[1], self.discovery[p[0]]))
        kept = set()
        used = 0
        for page in order:
            size = self.bytes[page[1]]
            if used + size > 8 * 2**30:
                break
            used += size
            kept.add(page)
        if any(tier and (node, 0) not in kept for node, tier in kept):
            raise ValueError("deep plane lost its shallow state")
        self.resident = kept
        self.peak = max(self.peak, used)


def replay(name, calls, sticky, weights, matrix_metric, witness):
    calls = [replace(r, depth=depth_for(name, r, sticky)) for r in calls]
    events = sorted((t, action, r.index, r) for r in calls for t, action in ((r.clock, 0), (r.finish, 1)))
    finite = PrefixCache(8 * 2**30, weights)
    eager = PrefixCache(8 * 2**30, weights)
    complete = PrefixCache(None, weights)
    hot = HotPlanes(weights)
    owner = {}
    seen_arrivals, seen_deep_arrivals = set(), set()
    all_prompts, shallow_prompts = EarlierPrompts(SIZE), EarlierPrompts(SIZE)
    all_arrivals = EarlierPrompts(SIZE)
    prices = {"positions": Metric(), "matrix_units": matrix_metric}
    end_to_end = {key: Counter() for key in prices}
    totals = Counter()
    envelopes = {name: Counter() for name in ("input_tails", "also_outputs")}
    for clock, items in groupby(events, key=lambda x: x[0]):
        group = list(items)
        arrivals = [r for _, action, _, r in group if action == 0]
        for req in arrivals:
            s, h, leads = finite.lookup(req)
            es, eh, _ = eager.lookup(req)
            cs, ch, _ = complete.lookup(req)
            fs, fh = hot.arrive(req)
            if any(lag <= 0 for lag in leads):
                raise ValueError("used an unpublished prefix")
            if req.index >= WARM:
                a = match(req.path, seen_arrivals)
                ah = match(req.path, seen_deep_arrivals)
                if a < cs or ah < ch:
                    raise ValueError("publication preceded arrival")
                work = cost(req, s * SIZE, h * SIZE)
                unlimited = cost(req, cs * SIZE, ch * SIZE)
                eservice = cost(req, es * SIZE, eh * SIZE)
                eextra = ((DEEP - SHALLOW) * SIZE * (len(req.path) - eh) if req.depth == SHALLOW else 0)
                bonus = (DEEP - SHALLOW) * SIZE * len(leads)
                other = local = unknown = 0
                if req.depth == DEEP:
                    for node in req.path[h:s]:
                        src = owner[node]
                        if src == 0 or req.session == 0:
                            unknown += 1
                        elif src == req.session:
                            local += 1
                        else:
                            other += 1
                totals.update(scored=1, deep=int(req.depth == DEEP), directly_helped=int(bonus > 0),
                              lazy_work=work, free_promotion_credit=bonus, eager_foreground=eservice,
                              eager_early_work=eextra, unlimited_work=unlimited, same_session_blocks=local,
                              other_session_blocks=other, missing_session_blocks=unknown,
                              unlimited_promotion_credit=(DEEP - SHALLOW) * SIZE * (cs - ch) * (req.depth == DEEP),
                              in_flight_only_any_positions=(a - cs) * SIZE,
                              in_flight_only_deep_positions=(ah - ch) * SIZE * (req.depth == DEEP))
                path = (0, *req.path)
                ready_bounds = all_prompts.upper(path, req)
                for mode, maximum, shallow in zip(envelopes, ready_bounds,
                                                   shallow_prompts.upper(path, req), strict=True):
                    envelopes[mode]["floor"] += req.depth * (req.length - maximum)
                    if req.depth == DEEP:
                        envelopes[mode]["credit"] += (DEEP - SHALLOW) * max(0, shallow - ch * SIZE)
                # Ties, if present, get a complete hit in the grant-all-arrivals relaxation.
                arrival_bound = all_arrivals.upper(path, req)[1] if len(arrivals) == 1 else req.length
                for label, metric in prices.items():
                    charges = end_to_end[label]
                    full = metric.prefix(req.length)
                    for policy, low, high in (("lru", s, h), ("frequency", fs, fh), ("eager", es, eh)):
                        charge = SHALLOW * (full - metric.prefix(SIZE * low))
                        if req.depth == DEEP:
                            charge += (DEEP - SHALLOW) * (full - metric.prefix(SIZE * high))
                        elif policy == "eager":
                            charge += (DEEP - SHALLOW) * (metric.prefix(len(req.path) * SIZE)
                                                         - metric.prefix(eh * SIZE))
                        charges[policy] += charge
                    end = req.length + max(0, req.output - 1)
                    charges["common_decode"] += req.depth * (metric.prefix(end) - full)
                    charges["ready_floor"] += req.depth * (full - metric.prefix(ready_bounds[1]))
                    charges["all_arrivals_floor"] += req.depth * (full - metric.prefix(arrival_bound))
                if not sticky:
                    witness.append([name, req.index, req.clock, req.finish, req.length, req.output, req.depth,
                                    s, h, cs, ch, a, ah, local, other, unknown, work, bonus, es, eh,
                                    fs, fh, ready_bounds[1], arrival_bound])
            finite.touch(req.path)
            eager.touch(req.path)
        for req in arrivals:
            seen_arrivals.update(req.path)
            all_arrivals.add((0, *req.path), req)
            if req.depth == DEEP:
                seen_deep_arrivals.update(req.path)
        for _, action, _, req in group:
            if action != 1:
                continue
            for node in req.path:
                if node not in finite.entries:
                    owner[node] = req.session
            published = replace(req, clock=clock)
            finite.retain(published, req.depth)
            eager.retain(published, DEEP)
            complete.retain(published, req.depth)
            hot.publish(req)
            path = (0, *req.path)
            all_prompts.add(path, req)
            if req.depth == SHALLOW:
                shallow_prompts.add(path, req)
    for charges in end_to_end.values():
        ordinary = min(charges[key] for key in ("lru", "frequency", "eager"))
        decode = charges["common_decode"]
        for key in ("ready", "all_arrivals"):
            floor = charges[key + "_floor"]
            if floor > ordinary:
                raise ValueError("free infinite history excluded an attainable prefill")
            charges[key + "_total_upper"] = (ordinary + decode) / (floor + decode) if floor + decode else None
        if charges["all_arrivals_floor"] > charges["ready_floor"]:
            raise ValueError("imaginary early availability increased work")
    return dict(depth_policy="session" if sticky else "request", counts=dict(totals),
                fixed_residency_upper=ratio(totals["lazy_work"], totals["free_promotion_credit"]),
                unlimited_upper=ratio(totals["unlimited_work"], totals["unlimited_promotion_credit"]),
                unlimited_anonymous={k: dict(**v, upper=ratio(v["floor"] + v["credit"], v["credit"]))
                                     for k, v in envelopes.items()},
                total_work={k: dict(v) for k, v in end_to_end.items()},
                peak_cache_bytes=finite.peak, eager_peak_bytes=eager.peak, frequency_peak_bytes=hot.peak)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "capacity", "report", "witnesses"):
        p.add_argument(name, type=Path)
    p.add_argument("--pricing", type=Path, required=True)
    args = p.parse_args()
    raw = args.capacity.read_bytes()
    price_bytes = args.pricing.read_bytes()
    geometry = json.loads(price_bytes)["pricing"]
    if geometry["name"] != "dense_projections_and_causal_QK_AV":
        raise ValueError("expected analytical Ouro matrix geometry")
    matrix_metric = Metric(geometry["linear_term"])
    weights = {r["depth"]: SIZE * (r["full_kv_bytes_per_position"] + (4096 if r["depth"] == SHALLOW else 0))
               for r in json.loads(raw)["models"]["ouro"]}
    if args.report.exists() or args.witnesses.exists():
        raise ValueError("occupied output")
    panels, witness = [], []
    for name in SOURCES:
        calls, stats = load(args.directory, name)
        for sticky in (False, True):
            result = replay(name, calls, sticky, weights, matrix_metric, witness)
            if result["counts"]["scored"] != stats["score_eligible"]:
                raise ValueError("incomplete scoring suffix")
            panels.append(dict(trace=name, coverage=stats, **result))
    with args.witnesses.open("xb") as out:
        with gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0) as stream:
            for row in witness:
                stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    with args.report.open("x") as out:
        json.dump(dict(revision="ba89a343a048073dda72617bb6087910da6214d0", source_ranges=SOURCES,
                       geometry_sha256=hashlib.sha256(raw).hexdigest(), bytes_per_block=weights,
                       witness_sha256=hashlib.sha256(args.witnesses.read_bytes()).hexdigest(),
                       witness_columns=["trace", "file_row", "arrival_us", "publication_us", "input_length",
                                        "output_length", "depth", "low_hit_blocks", "high_hit_blocks",
                                        "infinite_low", "infinite_high", "all_arrived_low", "all_arrived_high",
                                        "same_session_promotion", "cross_session_promotion", "unknown_session_promotion",
                                        "lazy_work", "free_promotion_credit", "eager_low", "eager_high",
                                        "frequency_low", "frequency_high", "optimistic_ready_positions",
                                        "optimistic_arrived_positions"],
                       matrix_flops_per_unit=geometry["flops_per_unit"], geometry=geometry,
                       pricing_sha256=hashlib.sha256(price_bytes).hexdigest(),
                       panels=panels),
                  out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
