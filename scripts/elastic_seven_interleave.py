"""Price a fixed local event order and every interleaving of three guest block graphs."""
import ctypes
from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np

from elastic_deadline_graph import graph
from elastic_seven_inputs import GUESTS
from elastic_source_program import fee


EMPTY = (0, 0, ())


def form(work):
    return sum(op[3] for op in work), sum(op[4] for op in work), tuple(sorted(op[5] for op in work if op[5]))


class Interleave:
    def __init__(self, library, panel, guests, end):
        self.p = panel
        self.guests = {int(r): value for r, value in guests.items()}
        self.end = end
        self.call = ctypes.CDLL(str(library.resolve())).fit_guests
        i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        t = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        cint = ctypes.c_int
        self.call.argtypes = [t, cint, i, i, t, cint, i, t, cint, i, t, cint, i, t,
                              ctypes.c_int64, cint, i, t]
        self.call.restype = cint

    @lru_cache(maxsize=32768)
    def price(self, kinds):
        target = sum(k[0] for k in kinds)
        heads = sum(k[1] for k in kinds)
        bands = [b for k in kinds for b in k[2]]
        if target + 13 * len(bands) > 64 or heads > 64:
            return -1
        draft = fee(self.p.profiles, bands, "2048_tail") if bands else 0
        return max(self.p.core[target], draft) + self.p.head[heads]

    def guest_graph(self, r, mode):
        account = self.guests[r]
        n = account["horizon"]
        if mode == "ignore":
            n = 0
        offer = dict(copy=account["copy"], mask=account["mask"] or [0]*n)
        if mode == "gift":
            offer = dict(copy=[12]*n, mask=[0]*n)
        elif mode == "native":
            offer = dict(copy=[0]*n, mask=[0]*n)
        elif mode not in ("sources", "ignore"):
            raise ValueError(mode)
        size, arcs = graph(self.p.by[r], offer, n, detached=mode != "gift")
        if mode == "gift":
            arcs = [replace(a, kind=(a.kind[0], 0, 0), method="gift") for a in arcs]
        return size, arcs

    def solve(self, master, modes, keep):
        graphs = [self.guest_graph(r, mode) for r, mode in zip(GUESTS, modes, strict=True)]
        return self.interleave(master, GUESTS, graphs, modes, keep)

    def interleave(self, master, rows, graphs, modes, keep):
        assert len(rows)==len(graphs)==3
        local = []
        events = master["events"]
        master_types = [EMPTY]
        prefixes = {}
        for idx, (_, name, info) in enumerate(events):
            if name == "prefill":
                r = info
                prefixes[r] = idx
                o = self.p.by[r]
                local.append((o.release, o.first_due, self.p.pref[r], 0))
            else:
                shape = form(info)
                if shape not in master_types:
                    master_types.append(shape)
                due = min((self.p.by[r].first_due + (anchor+1)*self.p.by[r].gap
                           for r, anchor, _, _, _, _, got in info if got), default=self.end)
                local.append((0, min(due, self.end), -1, master_types.index(shape)))
        gates = np.array([prefixes[r] for r in rows], dtype=np.int32)
        groups = []
        args = []
        for size, arcs in graphs:
            types = [EMPTY]
            offsets = np.zeros(size+1, dtype=np.int32)
            counts = np.zeros(size, dtype=np.int32)
            records = []
            for edge in arcs:
                w, h, b = edge.kind
                shape = (w, h, (b,) if b else ())
                if shape not in types:
                    types.append(shape)
                offsets[edge.source+1] += 1
                counts[edge.target] += 1
                records.append((edge.target, types.index(shape), min(self.end, edge.due), counts[edge.target]))
            assert max(counts) <= 31
            groups.append(types)
            args.extend((np.cumsum(offsets, dtype=np.int32),
                         np.array(records, dtype=np.int64).reshape(-1,4), size))
        table = np.array([self.price(t) for t in product(master_types, *groups)], dtype=np.int64)
        shaped = table.reshape(len(master_types), *map(len, groups))
        for axis in range(4):
            solo = shaped[tuple(slice(None) if j == axis else 0 for j in range(4))]
            dims = [1]*4
            dims[axis] = len(solo)
            assert np.all((shaped < 0) | (shaped >= solo.reshape(dims)))
        capacity = len(events) + sum(n for n, _ in graphs)
        route = np.zeros((capacity, 4), dtype=np.int32)
        stats = np.zeros(2, dtype=np.int64)
        used = self.call(np.array(local, dtype=np.int64), len(local), gates, *args,
                         np.array(list(map(len, groups)), dtype=np.int32), table, self.end,
                         keep, route, stats)
        assert used >= -1
        result = dict(modes=list(modes), possible=used>=0, states=int(stats[0]), graph_sizes=[n for n,_ in graphs])
        if used < 0:
            return result
        result["finish_ns"] = int(stats[1])
        if not keep:
            return result
        now = step = 0
        current = [0]*3
        trace = []
        for joint in route[:used][::-1]:
            local_work = []
            guest_work = []
            for j, chosen in enumerate(joint[1:]):
                if chosen:
                    edge = graphs[j][1][chosen-1]
                    assert step > gates[j] and edge.source == current[j]
                    current[j] = edge.target
                    guest_work.append([rows[j], edge.anchor, edge.method, *edge.kind, edge.emitted])
            if joint[0]:
                _, kind, info = events[step]
                step += 1
                if kind == "prefill":
                    assert not guest_work
                    now = max(now, self.p.by[info].release) + self.p.pref[info]
                    assert now <= self.p.by[info].first_due
                    trace.append([now, kind, info])
                    continue
                local_work = info
            actions = local_work + guest_work
            cost = self.price((form(actions),))
            assert cost >= 0
            now += cost
            for r, anchor, _, _, _, _, emitted in actions:
                assert not emitted or now <= self.p.by[r].first_due + (anchor+1)*self.p.by[r].gap
            trace.append([now, "work", actions])
        assert step == len(events) and current == [n-1 for n, _ in graphs]
        assert now == result["finish_ns"] and now <= self.end
        result["events"] = trace
        return result
