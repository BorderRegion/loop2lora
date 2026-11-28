"""Check the local order, per-client obligations and reverse reachability independently."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_deadline_programs import DRIVERS, evidence, read
from elastic_seven_case import MASTERS
from elastic_seven_inputs import GUESTS
from elastic_seven_interleave import Interleave
from elastic_seven_windows import build
from elastic_source_program import fee


def check_trace(panel, master, record, accounts):
    now = 0
    core_visits = Counter()
    completed = Counter()
    inflight = {}
    admitted = set()
    projected = []
    hidden_ns = 0
    for stop, kind, actions in record["events"]:
        if kind == "prefill":
            r = actions
            assert r not in admitted
            admitted.add(r)
            now = max(now, panel.by[r].release) + panel.pref[r]
            assert now <= panel.by[r].first_due
            projected.append((kind, r))
        else:
            regular = [item for item in actions if item[0] in DRIVERS]
            if regular:
                projected.append((kind, regular))
            widths = heads = 0
            histories = []
            for r, anchor, method, w, h, band, emitted in actions:
                assert r in admitted
                widths += w
                heads += h
                if band:
                    histories.append(panel.by[r].prompt+anchor)
                if r in GUESTS:
                    assert method == "gift" and w > 0 and w <= 13 and h == band == 0
                    assert completed[r] == anchor
                    expected, loops = inflight.get(r, (w,0))
                    assert expected == w
                    loops += 1
                    core_visits[r] += w
                    if emitted:
                        assert emitted == w and loops == panel.by[r].depth
                        inflight.pop(r, None)
                    else:
                        assert loops < panel.by[r].depth
                        inflight[r] = w,loops
                if emitted:
                    assert anchor == completed[r]
                    assert stop <= panel.by[r].first_due+(anchor+1)*panel.by[r].gap
                    completed[r] += emitted
            assert widths+13*len(histories) <= 64 and heads<=64
            draft = fee(panel.profiles,histories,"2048_tail") if histories else 0
            target = panel.core[widths]
            hidden_ns += min(target,draft)
            now += max(target,draft) + panel.head[heads]
        assert now == stop
    assert projected == [(k,a) for _,k,a in master["events"]]
    assert not inflight and [completed[r] for r in DRIVERS] == [37,21,18]
    for r,mode in zip(GUESTS,record["modes"],strict=True):
        n = 0 if mode == "ignore" else accounts["guests"][str(r)]["horizon"]
        assert completed[r] == n and core_visits[r] == panel.by[r].depth*n
    assert now == record["finish_ns"] and now <= accounts["deadline_ns"]
    return dict(finish_ns=now,guest_positions=dict(core_visits),hidden_core_ns=hidden_ns)


def main(reverse_library, directory, output):
    panel, order, _, offers = evidence()
    accounts = read(directory/"accounts.json")
    reverse = Interleave(reverse_library, panel, accounts["guests"], accounts["deadline_ns"])
    checked, witnesses = {}, {}
    for layout, (name, keys) in MASTERS.items():
        master = read(Path("evidence/226")/name)
        for key in keys:
            master = master[key]
        for path in sorted(directory.glob(layout+"-*.json")):
            raw = read(path)["result"]
            back = reverse.solve(master, raw["modes"], False)
            assert back["possible"] == raw["possible"]
            checked[path.stem] = back.get("finish_ns",-1)
            if "events" in raw:
                witnesses[path.stem] = check_trace(panel, master, raw, accounts)
    assert len(checked) == 18 and len(witnesses)==7
    cut = read(directory/"windows.json")["result"]
    assert cut["objective_overtime_ms"] == 0 and cut["maximum_abs_violation"] < 1e-7
    model, _, _, _ = build(panel, order, offers, accounts["guests"], accounts["deadline_ns"])
    x = np.zeros(len(model.cost))
    for j,value in cut["nonzero_primal"]:
        x[j] = value
    assert np.dot(model.cost,x) == 0
    assert max(np.max(abs(model.matrix(model.eq)@x-model.rhs)), np.max(model.matrix(model.ub)@x-model.limit),
               np.max(x-model.upper), np.max(-x)) < 1e-7
    with output.open("x") as stream:
        json.dump(dict(independent_latest_start_ns=checked,witness_invoices=witnesses,
                       verified_fractional_primal_entries=len(cut["nonzero_primal"]),
                       accounts_sha256=digest(directory/"accounts.json"),window_sha256=digest(directory/"windows.json")),
                  stream,separators=(",",":"))
        stream.write("\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reverse_library",type=Path)
    cli.add_argument("directory",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.reverse_library,args.directory,args.output)
