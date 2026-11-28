"""A rational upper bound for co-dispatching whole Floodgates draft packets and native verification."""

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache
from itertools import product
import json
from math import gcd
from pathlib import Path

from scipy.optimize import linprog

from elastic_arrival_envelope import CORE, digest, price_table


PACKET = 13
CAP = 64


@dataclass(frozen=True)
class Action:
    drafts: int
    verifies: int
    verified_positions: int
    mixed_ns: int
    separate_ns: int


def packet_prices(raw, requests):
    # A full mask block has bidirectional attention. A separated drafter can pad a
    # group or buy several groups, each of which must contain whole blocks.
    alone = [0]
    for count in range(1, requests + 1):
        alone.append(min(t + alone[max(0, count - int(w) // PACKET)]
                         for w, t in raw.items() if int(w) >= PACKET))
    return alone


def whole_packet_tariff(raw):
    menu = [(int(width), cost) for width, cost in raw.items()]

    @cache
    def charge(drafts, targets):
        if drafts == 0 and targets == 0:
            return 0
        choices = []
        for width, cost in menu:
            for count in range(min(drafts, width // PACKET) + 1):
                take = min(targets, width - count * PACKET)
                if count or take:
                    choices.append(cost + charge(drafts - count, targets - take))
        return min(choices)

    return charge


def actions(active, price, draft, joint):
    result = []
    for d in range(min(active, CAP // PACKET) + 1):
        for v in range(active - d + 1):
            for w in range(v, min(PACKET * v, CAP - PACKET * d) + 1):
                positions = PACKET * d + w
                if positions:
                    result.append(Action(d, v, w, joint(d, w), draft[d] + price[w]))
    return result


def certificate(options, depth):
    # The LP only identifies a candidate extremal pair. All upper and lower inequalities below are exact.
    balance = [a.verifies - depth * a.drafts for a in options]
    mixed = [a.mixed_ns / 1e6 for a in options]
    separate = [a.separate_ns / 1e6 for a in options]
    opt = linprog([-s for s in separate], A_eq=[mixed, balance], b_eq=[1, 0], bounds=(0, None),
                  method="highs-ds")
    if not opt.success:
        raise ValueError(opt.message)
    support = [i for i, x in enumerate(opt.x) if x > 1e-10]
    counts = [1]
    if len(support) == 2:
        p, q = (balance[i] for i in support)
        assert p * q < 0
        divisor = gcd(abs(p), abs(q))
        counts = [abs(q) // divisor, abs(p) // divisor]
    else:
        assert len(support) == 1 and balance[support[0]] == 0
    s = sum(n * options[i].separate_ns for n, i in zip(counts, support, strict=True))
    m = sum(n * options[i].mixed_ns for n, i in zip(counts, support, strict=True))
    ratio = Fraction(s, m)
    assert sum(n * balance[i] for n, i in zip(counts, support, strict=True)) == 0
    # Plain target work supplies additional visits. Its optimum is either on the balanced
    # boundary or a single nonnegative-balance action. A nonpositive potential covers both.
    unbalanced = max((i for i, b in enumerate(balance) if b >= 0),
                     key=lambda i: Fraction(options[i].separate_ns, options[i].mixed_ns))
    extended = max(ratio, Fraction(options[unbalanced].separate_ns, options[unbalanced].mixed_ns))
    def potential(r, allow_plain):
        lows = [(a.separate_ns - r * a.mixed_ns) / b
                for a, b in zip(options, balance, strict=True) if b > 0]
        highs = [(a.separate_ns - r * a.mixed_ns) / b
                 for a, b in zip(options, balance, strict=True) if b < 0]
        lam = max(lows)
        assert lam <= min(highs) and (not allow_plain or lam <= 0)
        assert all(a.separate_ns <= r * a.mixed_ns + lam * b for a, b in zip(options, balance, strict=True))
        return str(lam)
    peak = max(options, key=lambda a: Fraction(a.separate_ns, a.mixed_ns))
    return dict(depth=depth, enumerated=len(options), same_work_bound=str(ratio),
                same_work_potential_ns=potential(ratio, False), plain_allowed_bound=str(extended),
                plain_allowed_potential_ns=potential(extended, True),
                certificate_support=[dict(count=n, **asdict(options[i])) for n, i in zip(counts, support, strict=True)],
                best_nonnegative_balance=asdict(options[unbalanced]),
                isolated_pass_ratio=str(Fraction(peak.separate_ns, peak.mixed_ns)), isolated_pass=asdict(peak))


def main(output):
    raw = json.loads(CORE.read_bytes())["price_menus_ns"]["bare_core"]
    menu = price_table(raw, CAP)
    draft = packet_prices(raw, 32)
    joint = whole_packet_tariff(raw)
    assert all(joint(i, 0) == draft[i] for i in range(5))
    result = {}
    for active, depth in product((1, 2, 4, 8, 16, 32), (4, 8)):
        opts = actions(active, menu, draft, joint)
        assert all(0 < a.mixed_ns <= a.separate_ns for a in opts)
        result.setdefault(active, {})[depth] = certificate(opts, depth)
    with output.open("x") as stream:
        json.dump(dict(source=str(CORE), sha256=digest(CORE), packet=PACKET, max_dispatch=CAP,
                       price_ns=menu, whole_draft_price_ns=draft, panels=result,
                       scope="Same block work, released indivisible 13-position Ouro draft, one or more target "
                             "visits per verified block at each native depth, quantized widths only via measured "
                             "bare Core price closure, no role-specific or host charges. Steady closed-work time, "
                             "not independent client deadlines or a hardware peak."), stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
