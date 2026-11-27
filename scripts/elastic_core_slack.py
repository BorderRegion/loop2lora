"""Price extra Core positions against the cheapest partition of the same mandatory histories."""

import argparse
from collections import Counter
from functools import cache
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from elastic_stage_bound import prices


def price_panel(options, max_roots=32):
    # At a fixed measured price a call provides W positions across M independent
    # histories. Give the oracle free dummy positions and arbitrary legal work
    # to fill remaining positions. Dependency and page-transfer costs only tighten it.
    cheapest = {}
    for row in options:
        shape = (row["w"] // row["q"], row["w"])
        ns = round(row["ms"] * 1_000_000)
        if ns <= 0:
            raise ValueError("invalid measured price")
        if shape not in cheapest or ns < cheapest[shape]["ns"]:
            cheapest[shape] = dict(histories=shape[0], positions=shape[1], ns=ns,
                                   physical=row["physical"], mode=row["mode"], policy=row["policy"])
    if (1, 1) not in cheapest:
        raise ValueError("missing paid native singleton")
    menu = list(cheapest.values())

    @cache
    def cover(histories, positions):
        if histories == positions == 0:
            return 0, -1
        return min((item["ns"] + cover(max(0, histories - item["histories"]),
                                       max(0, positions - item["positions"]))[0], i)
                   for i, item in enumerate(menu))

    def witness(histories, positions):
        bills = []
        while histories or positions:
            _, index = cover(histories, positions)
            bills.append(index)
            item = menu[index]
            histories = max(0, histories - item["histories"])
            positions = max(0, positions - item["positions"])
        return bills

    counts = []
    for roots in range(1, max_roots+1):
        base, _ = cover(roots, roots)
        # The registered largest speculative horizon is four more positions per request.
        upper = 5 * roots
        affordable = max(n for n in range(roots, upper+1) if 100*cover(roots, n)[0] <= 105*base)
        rate, positions = max((Fraction(n*base,roots*cover(roots,n)[0]),n)
                              for n in range(roots,affordable+1))
        counts.append(dict(roots=roots, base_ns=base, extra=affordable-roots,
                           base_calls=witness(roots, roots), granted_ns=cover(roots, affordable)[0],
                           granted_calls=witness(roots, affordable),
                           next_ns=cover(roots, affordable+1)[0] if affordable<upper else None,
                           all_useful_core_rate_upper=str(rate),rate_witness_positions=positions))
    return dict(menu=menu, occupancies=counts)


def trace_opportunities(path, panels):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError(f"incomplete trace {path}")
    result = []
    for arm in rows:
        if arm["kind"] != "arm" or arm["audit"]:
            continue
        histogram = Counter()
        for tick in arm["ticks"]:
            roots = len({slot for slot, _, _ in tick["rows"]})
            histogram[(roots, len(tick["rows"])-roots)] += 1
        for panel in panels:
            if panel["model"] != "ouro" or panel["depth"] != rows[0]["depth"]:
                continue
            caps = {r["roots"]:r["extra"] for r in panel["occupancies"]}
            result.append(dict(window=arm["window"], price_length=panel["length"],
                               observed_ticks=sum(histogram.values()),
                               positive_slack_ticks=sum(n for (a,_),n in histogram.items() if caps[a]),
                               ticks_with_multiple_requests_and_slack=sum(n for (a,_),n in histogram.items()
                                                                        if a>=2 and caps[a]),
                               max_extra_sum_on_fixed_root_clock=sum(n*caps[a] for (a,_),n in histogram.items()),
                               actual_optional_rows=sum(n*k for (_,k),n in histogram.items()),
                               actual_optional_rows_above_grant=sum(n*max(0,k-caps[a])
                                                                   for (a,k),n in histogram.items()),
                               roots_and_optional=[[a,k,n] for (a,k),n in sorted(histogram.items())]))
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=result)


def main(args):
    groups = {}
    for path in [*args.curves,*args.partial_curves]:
        raw = path.read_bytes()
        records = [json.loads(line) for line in raw.splitlines()]
        header = records[0]
        finished=records[-1]["kind"]=="complete"
        if not finished and path not in args.partial_curves:
            raise ValueError(f"incomplete stage prices {path}")
        for length in header["lengths"]:
            options = prices(records,length).get("core",[])
            if not options:
                continue
            key = header["model"],header["depth"],length
            choice, sources = groups.setdefault(key, ([], []))
            choice.extend(options)
            source=dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest())
            if not finished:
                cells=[r for r in records if r["kind"]=="price" and r["stage"]=="core" and r["length"]==length]
                if any(len(s)!=header["repeats"] for r in cells for s in r["event_host_ms"].values()):
                    raise ValueError("partial result contains an incomplete timing cell")
                source.update(complete_run=False,completed_widths=sorted({r["logical_w"] for r in cells}),
                              requested_widths=header["widths"])
            sources.append(source)
    panels=[]
    for (model,depth,length), (options,sources) in groups.items():
        provenance = sources[0] if len(sources)==1 else {"sources":sources}
        panels.append(dict(model=model,depth=depth,length=length,**provenance,**price_panel(options)))
    with args.output.open("x") as out:
        json.dump(dict(scope="serial measured Core price menu, additive host medians rounded to nanoseconds; "
                             "a distinct mandatory histories and at most four extra positions per request; "
                             "no synchronization, shape conversion, rejection, deadline or causality cost beyond the menu",
                       replay="occupancies of observed schedules at a fixed panel length; not service times "
                              "or an upper bound on a different policy's open-loop goodput",
                       panels=panels,traces=[trace_opportunities(p,panels) for p in args.traces]),
                  out,allow_nan=False,separators=(",",":"))
        out.write("\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--curves",type=Path,nargs="+",required=True)
    parser.add_argument("--partial-curves",type=Path,nargs="*",default=[])
    parser.add_argument("--traces",type=Path,nargs="*",default=[])
    main(parser.parse_args())
