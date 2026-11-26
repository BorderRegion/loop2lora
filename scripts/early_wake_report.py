"""Audit verified outputs and the exact number of pipeline groups charged to restarts."""

import argparse
import json
from pathlib import Path


def audit(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("incomplete panel")
    config = rows[0]
    depth, stride = config["depth"], config["stride"]
    prompts = {row["i"]: row for row in rows if row["kind"] == "prompt"}
    arms = {(row["i"], row["arm"]): row for row in rows if row["kind"] == "arm"}
    reports = []
    for (i, name), row in arms.items():
        words = row["words"]
        serial = arms[i, "serial"]["words"]
        raw = arms[i, "raw"]["words"]
        def divergence(reference):
            return next((j + 1 for j, (a, b) in enumerate(zip(reference, words)) if a != b),
                        None if len(words) == len(reference) else min(len(words), len(reference)) + 1)
        entry = dict(i=i, domain=prompts[i]["domain"], arm=name, n=len(words), seconds=row["seconds"],
                     divergence_from_serial=divergence(serial), divergence_from_raw=divergence(raw))
        events = row["events"]
        if events:
            checked = [ev for ev in events if "verified" in ev]
            if [ev["actual"] for ev in checked] != words:
                raise AssertionError("event trace differs from committed stream")
            prefix = len(prompts[i]["ids"])
            if [ev["verified"] for ev in checked] != list(range(prefix, prefix + len(words))):
                raise AssertionError("verification skipped a position")
            restarts = sum(ev["actual"] != ev["proposal"] for ev in checked[:-1])
            lag = depth // stride - int(name != "late")
            groups = len(words) + lag * (restarts + 1)
            if groups != len(events):
                raise AssertionError(f"group identity violated: {i=} {name=} {groups=} actual={len(events)}")
            entry.update(groups=groups, lag=lag, restarts=restarts, mistakes=sum(
                ev["actual"] != ev["proposal"] for ev in checked),
                discarded=sum(ev["discarded"] for ev in checked), core_calls=groups * stride,
                active_core_rows=sum(ev["core_rows"] for ev in events) * stride,
                active_coda_rows=sum(ev["coda_rows"] for ev in events),
                ms_group=1000 * row["seconds"] / groups)
        reports.append(entry)
    aggregates = {}
    for domain in ["all"] + sorted({p["domain"] for p in prompts.values()}):
        filtered = [r for r in reports if domain == "all" or r["domain"] == domain]
        summary = {}
        for name in sorted({r["arm"] for r in filtered}):
            group = [r for r in filtered if r["arm"] == name]
            entry = {key: sum(r[key] for r in group) for key in ("n", "seconds")}
            if group[0].get("groups"):
                for key in ("groups", "mistakes", "discarded", "restarts", "core_calls", "active_core_rows"):
                    entry[key] = sum(r[key] for r in group)
                entry["ms_group"] = 1000 * entry["seconds"] / entry["groups"]
            entry["tokens_s"] = entry["n"] / entry["seconds"]
            entry["matches_serial"] = all(r["divergence_from_serial"] is None for r in group)
            entry["matches_raw"] = all(r["divergence_from_raw"] is None for r in group)
            entry["total_s_with_prefill"] = entry["seconds"] + sum(
                prompts[r["i"]]["prefill_s"] + (prompts[r["i"]]["shallow_coda_s"] if name.startswith("early") else 0)
                for r in group)
            summary[name] = entry
        baseline = min(("early", "early_dynamic", "late"), key=lambda name: summary[name]["seconds"])
        for name in ("lead", "latest"):
            entry = summary[name]
            entry["vs_fast_control"] = summary[baseline]["seconds"] / entry["seconds"]
            entry["vs_fixed_early"] = summary["early"]["seconds"] / entry["seconds"]
            entry["vs_late"] = summary["late"]["seconds"] / entry["seconds"]
            entry["vs_raw"] = summary["raw"]["seconds"] / entry["seconds"]
        # Isolate the effect of the one-group head start, holding late-entry errors fixed.
        old = summary["late"]
        segments = old["restarts"] + len({r["i"] for r in filtered if r["arm"] == "late" and r["n"]})
        same_errors = old["groups"] - segments
        aggregates[domain] = dict(faster_control=baseline, arms=summary,
                                  matched_error_group_ratio=old["groups"] / same_errors)
    return dict(depth=depth, stride=stride, prompts=len(prompts), trajectories=reports, by_domain=aggregates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    print(json.dumps(audit(parser.parse_args().panel), indent=2, allow_nan=False))
