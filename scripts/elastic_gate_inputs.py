"""Freeze real arrival windows and audit the work at full-depth commit in E146."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import median


AZURE_SHA = "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"
REVISION = "790921015d50dd6aae7f7e47f39ba0e235ad6b08"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ticks(timestamp):
    whole, fraction = timestamp.split(".")
    if len(fraction) != 7:
        raise ValueError(f"unexpected timestamp precision {timestamp}")
    seconds = datetime.fromisoformat(whole) - datetime(1970, 1, 1)
    return (seconds.days * 86400 + seconds.seconds) * 10_000_000 + int(fraction)


def windows(rows, times):
    # Selection uses arrivals alone. Reserve an independent burst in each quarter.
    selected = []
    for quarter in range(4):
        first, last = len(rows) * quarter // 4, len(rows) * (quarter + 1) // 4
        candidates = []
        for start in range(first, last - 47, 48):
            spans = [times[start + offset + 15] - times[start + offset] for offset in (0, 16, 32)]
            if min(spans) <= 0:
                continue
            contrast = min(spans[0], spans[2]) / spans[1]
            candidates.append((contrast, -start, spans))
        contrast, neg_start, spans = max(candidates)
        start = -neg_start
        selected.append(dict(
            split="development" if quarter < 2 else "holdout", quarter=quarter,
            start_row_zero_based=start, middle_rate_over_faster_edge=contrast,
            rates_per_s=[15 * 1e7 / span for span in spans],
            requests=[dict(row=j, arrival_100ns=times[j] - times[start],
                           input_tokens=int(rows[j]["ContextTokens"]),
                           output_budget=int(rows[j]["GeneratedTokens"]))
                      for j in range(start, start + 48)]))
    return selected


def audit_arm(record, depth, stride):
    open_depth = {}
    discarded_work = committed = steps = 0
    for event in record["events"]:
        advancing = list(open_depth)
        new = event["new"]
        if new is not None:
            assert new not in open_depth
            open_depth[new] = 0
            if record["arm"] != "late_latest":
                advancing.append(new)
        private = int(new is not None and record["arm"] != "early_dynamic")
        assert event["core_rows"] == len(advancing) + private
        for pos in advancing:
            open_depth[pos] += stride
        steps += event["core_rows"] * stride
        if "verified" in event:
            pos = event["verified"]
            assert pos == next(iter(open_depth))
            assert open_depth.pop(pos) == depth
            assert event["actual"] == record["words"][committed]
            committed += 1
            if event["actual"] != event["proposal"]:
                assert len(open_depth) == event["discarded"]
                discarded_work += sum(open_depth.values())
                open_depth.clear()
    assert committed == len(record["words"])
    return dict(prompt=record["i"], arm=record["arm"], committed=committed,
                full_target_rows_at_commit=depth * committed,
                remaining_target_rows_for_those_input_positions=0,
                discarded_target_rows=discarded_work, total_core_rows=steps,
                open_positions_at_drain=len(open_depth))


def main(args):
    if digest(args.azure) != AZURE_SHA:
        raise ValueError("Azure conversation trace revision mismatch")
    with args.azure.open() as stream:
        rows = list(csv.DictReader(stream))
    times = [ticks(r["TIMESTAMP"]) for r in rows]
    assert all(y >= x for x, y in zip(times, times[1:]))
    duration = (times[-1] - times[0]) / 1e7
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    assert panel[0]["kind"] == "setup" and panel[-1]["kind"] == "complete"
    audit = [audit_arm(r, panel[0]["depth"], panel[0]["stride"]) for r in panel
             if r.get("arm") in ("latest", "late_latest", "early_dynamic")]
    assert len(audit) == 12
    stage = json.loads(args.stage.read_text())
    assert stage["checkpoint"] and stage["context"] == 64
    records = stage["records"]
    prices = {}
    for w in (1, 2, 4, 8, 16):
        prices[w] = {name: median(r["host_ms"] for r in records
                                  if r["stage"] == name and r["batch"] == w)
                     for name in ("prelude", "core", "coda")}
    middle = len(rows) // 2
    development_rate = sum(int(r["GeneratedTokens"]) for r in rows[:middle]) * 1e7 / (times[middle-1]-times[0])
    p = prices[16]
    stage_rate = 16000 / (p["prelude"] + 16*p["core"] + p["coda"])
    dilation = math.ceil(development_rate / (0.75*stage_rate))
    result = dict(azure=dict(revision=REVISION, sha256=AZURE_SHA, requests=len(rows),
                             first=rows[0]["TIMESTAMP"], last=rows[-1]["TIMESTAMP"],
                             timestamp_unit_ns=100, tied=len(times)-len(set(times)),
                             mean_arrivals_per_s=len(rows)/duration,
                             supplied_output_tokens_per_s=sum(int(r["GeneratedTokens"]) for r in rows)/duration,
                             development_reference=dict(output_tokens_per_s=development_rate,
                                                        stage_only_tokens_per_s=stage_rate,
                                                        target_fraction=0.75, time_dilation=[1,dilation]),
                             windows=windows(rows, times)),
                  archived_work=dict(sha256=digest(args.panel), depth=panel[0]["depth"],
                                     stride=panel[0]["stride"], arms=audit),
                  archived_stage=dict(sha256=digest(args.stage), model="Huginn", context=64,
                                      device=stage["device"], host_median_ms=prices))
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("azure", "panel", "stage", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
