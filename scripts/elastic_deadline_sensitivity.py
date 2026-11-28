"""Check when a common target Core price perturbation admits the three prefixes in separate passes."""
import argparse
from copy import copy
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_deadline_audit import invoice, reverse
from elastic_deadline_graph import FlexibleCalendars, graph
from elastic_deadline_physics import Prices
from elastic_deadline_programs import DRIVERS, evidence, read


class SeparatePasses(Prices):
    def price(self, group, mixed):
        return super().price(group, False)


def main(flexible, fixed, reverse_library, output):
    panel, order, _, offers = evidence()
    graphs = [graph(panel.by[r], offers[r], offers[r]["horizon"], detached=True) for r in DRIVERS]
    source = Path("evidence/226/physics.json")
    deadline = read(source)["deadline_ns"]
    results = {}
    witnesses = {}

    def prices(basis_points):
        adjusted = copy(panel)
        adjusted.core = [v - v * basis_points // 10000 for v in panel.core]
        return adjusted, SeparatePasses(adjusted, 0, "pooled")

    def feasible(basis_points):
        if basis_points not in results:
            adjusted, tariff = prices(basis_points)
            solver = FlexibleCalendars(adjusted, flexible, fixed)
            solver.tariffs = tariff
            record = solver.solve(graphs, DRIVERS, order, False)
            results[basis_points] = record["possible"]
            if record["possible"]:
                witnesses[basis_points] = record
        return results[basis_points]

    levels = [0, 25, 50, 100, 200]
    for bps in levels:
        feasible(bps)
    assert not results[0]
    data = {}
    if results[200]:
        upper = next(bps for bps in levels if results[bps])
        lower = max(bps for bps in levels if bps < upper and not results[bps])
        while upper - lower > 1:
            middle = (upper + lower) // 2
            if feasible(middle):
                upper = middle
            else:
                lower = middle
        independent = {}
        for bps in (lower, upper):
            adjusted, tariff = prices(bps)
            latest = reverse(reverse_library, adjusted, order, graphs, tariff, deadline)
            assert (latest >= 0) == results[bps]
            independent[bps] = latest
        billing = invoice(witnesses[upper], prices(upper)[0], order, offers, 0, detached=True)
        assert billing["mixed_beats"] == 0
        data.update(first_feasible_bps=upper, reverse_latest_ns=independent,
                    invoice=billing, witness=witnesses[upper])
    with output.open("x") as f:
        json.dump(dict(source=digest(source), cases=dict(sorted(results.items())), **data,
                       scope="Common discount on target Core bodies only. Every prefill, draft and paid "
                       "head retains its price. Four other decode streams are free. This is price sensitivity, "
                       "not a new hardware timing."), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("flexible", "fixed", "reverse_library", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.flexible, args.fixed, args.reverse_library, args.output)
