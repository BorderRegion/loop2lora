"""Bound all full-window decode schedulers after sparse native EOS observations."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_stopping_windows import read_native
from elastic_whole_bound import make_constraints, pack
from elastic_whole_identification import serial_witness
from elastic_whole_inputs import data, full_window, outcome, prices
from elastic_whole_tight import pin_separator, prefill_cuts


def prefill_only(offers, pref):
    eligible = sorted((o.first_due - pref[o.row], o.row, o.release, pref[o.row]) for o in offers
                      if o.release + pref[o.row] <= o.first_due)
    latest = [r[0] for r in eligible]
    all_rows = (1 << len(eligible)) - 1
    states = {all_rows: (0, ())}
    layers = []
    while states:
        earliest, witness = min(states.values())
        layers.append(dict(states=len(states), earliest_ns=earliest))
        new = {}
        for mask, (clock, path) in states.items():
            choices = mask
            while choices:
                bit = choices & -choices
                _, row, release, duration = eligible[bit.bit_length() - 1]
                start = max(release, clock)
                finish = start + duration
                first_valid = bisect_left(latest, finish)
                # All earlier latest starts have expired at this physical clock.
                remaining = (mask ^ bit) & (-1 << first_valid)
                if remaining not in new or finish < new[remaining][0]:
                    new[remaining] = finish, (*path, (row, start, finish))
                choices ^= bit
        states = new
    return dict(max_success=len(witness), witness=witness, levels=layers)


def free_future(offers, sizes, pref, refs, tapes, core, fastest, cuts):
    matrix, bound, names, _ = make_constraints(offers, sizes, pref, refs, tapes, core, fastest, "given")
    if cuts:
        extra = np.zeros((len(cuts), len(offers)), dtype=np.int64)
        for i, (indices, limit) in enumerate(cuts):
            extra[i, list(indices)] = 1
            names.append(["prefill_set", [offers[j].row for j in indices], limit])
        matrix = np.vstack((matrix, extra))
        bound = np.concatenate((bound, [k for _, k in cuts]))
    separate = pin_separator(offers, sizes, pref, refs, tapes, core, fastest, "given")
    return pack(offers, matrix, bound, names, separate)


def analyze(native, output):
    refs, tapes, core, head, profiles, observed, sources = data()
    fresh, _ = read_native(native, refs, observed)
    panels = {}
    one = {d: d * core[1] + head[1] for d in (4, 8)}
    for q in (2, 3):
        for scale in (1, 20):
            offers = full_window(q, scale)
            for tariff in ("dev", "paid", "fresh"):
                pref = prices(offers, fresh if tariff == "fresh" else observed, "dev" if tariff == "dev" else "paid")
                first = prefill_only(offers, pref)
                cuts = prefill_cuts(offers, pref)
                variants = {}
                for world in ("earliest", "cap"):
                    lengths = {o.row: outcome(o, refs, world) for o in offers}
                    upper = free_future(offers, lengths, pref, refs, tapes, core, profiles["fastest"], cuts)
                    schedule = serial_witness(offers, lengths, pref, one)
                    variants[world] = dict(upper=min(upper["upper"], first["max_success"]),
                                           interval_certificate=upper, serial_native=schedule, lengths=lengths)
                panels[f"q{q}/x{scale}/{tariff}"] = dict(prefill=first, worlds=variants)
    sources[str(native)] = digest(native)
    with output.open("x") as f:
        json.dump(dict(panels=panels, sources=sources, scope="Monolithic exclusive prefill. The prefill DP "
                       "allows all decode work for free. Interval bounds grant perfect future tokens, free heads, "
                       "up to 13 in-flight targets per stream and 64 per batch. Native serial witnesses have "
                       "hindsight admission. All counts use the same original 48 arrivals per window."),
                  f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.native, args.output)
