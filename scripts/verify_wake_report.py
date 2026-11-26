"""Compare independently generated sequences, verified accounting, and repeat timings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


CONTROLS = ("raw", "early_dynamic", "late", "late_latest", "draft2", "draft4")


def first_difference(a, b):
    for index, (left, right) in enumerate(zip(a, b), 1):
        if left != right:
            return dict(output=index, observed=left, reference=right)
    if len(a) != len(b):
        return dict(output=min(len(a), len(b)) + 1, lengths=[len(a), len(b)])


def audit(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError("incomplete panel")
    config = rows[0]
    metadata = {r["i"]: r for r in rows if r["kind"] == "prompt"}
    arms = {(r["i"], r["arm"]): r for r in rows if r["kind"] == "arm"}
    documents = []
    for i, meta in metadata.items():
        samples = defaultdict(list)
        for (idx, arm), r in arms.items():
            if idx != i:
                continue
            name = arm.removesuffix("_repeat")
            words, events = r["words"], r["events"]
            if words != arms[i, name]["words"] or events != arms[i, name]["events"]:
                raise AssertionError("repeated run changed its execution trace")
            stats = dict(repetition=arm, seconds=r["seconds"], n=len(words),
                         raw_difference=first_difference(words, arms[i, "raw"]["words"]),
                         fixed_difference=first_difference(words, arms[i, "serial"]["words"]))
            if name.startswith("draft"):
                output, errors, retained, proposed = [], 0, 0, 0
                for ev in events:
                    if ev["start"] != len(meta["ids"]) + len(output):
                        raise AssertionError("block verification left a gap")
                    guesses, target = ev["guesses"], ev["target"]
                    eligible = len(target)
                    for j, w in enumerate(target):
                        if j < len(guesses) and guesses[j] != w:
                            errors += 1
                            eligible = j + 1
                            break
                        if j < len(guesses):
                            retained += 1
                        if w == config["eos"]:
                            eligible = j + 1
                            break
                    if eligible != ev["accepted_output"]:
                        raise AssertionError("incorrect first-disagreement rule")
                    proposed += len(guesses)
                    output.extend(target[:eligible])
                if words != output:
                    raise AssertionError("incorrect block stream")
                stats.update(groups=len(events), mistakes=errors, proposed=proposed, retained=retained,
                             core_calls=sum(ev["core_calls"] for ev in events))
            elif events:
                checked = [ev for ev in events if "verified" in ev]
                if words != [ev["actual"] for ev in checked]:
                    raise AssertionError("incorrect wavefront stream")
                start = len(meta["ids"])
                if list(range(start, start + len(words))) != [ev["verified"] for ev in checked]:
                    raise AssertionError("wavefront verification left a gap")
                lag = config["depth"] // config["stride"] - int(name not in ("late", "late_latest"))
                restarts = sum(ev["proposal"] != ev["actual"] for ev in checked[:-1])
                if len(events) != len(words) + lag * (1 + restarts):
                    raise AssertionError("group count does not match reset count")
                stats.update(groups=len(events), core_calls=len(events)*config["stride"], restarts=restarts,
                             mistakes=sum(ev["proposal"] != ev["actual"] for ev in checked),
                             discarded=sum(ev["discarded"] for ev in checked))
            samples[name].append(stats)
        documents.append(dict(i=i, domain=meta["domain"], prefill=meta["prefill_s"],
                              shallow_prefill=meta["shallow_coda_s"], arms=samples))
    pooled = {}
    for domain in ["all"] + sorted({doc["domain"] for doc in documents}):
        panel = [doc for doc in documents if domain == "all" or doc["domain"] == domain]
        timings = {}
        for method in panel[0]["arms"]:
            series = [doc["arms"][method] for doc in panel]
            seconds = sum(statistics.mean(r["seconds"] for r in reps) for reps in series)
            first = [reps[0] for reps in series]
            totals = {k: sum(r[k] for r in first) for k in
                      ("n", "groups", "core_calls", "mistakes", "restarts", "discarded", "proposed", "retained")
                      if k in first[0]}
            times = [sum(reps[j]["seconds"] for reps in series) for j in range(len(series[0]))]
            total_s = seconds + sum(doc["prefill"] for doc in panel)
            if method.startswith(("early", "draft")):
                total_s += sum(doc["shallow_prefill"] for doc in panel)
            timings[method] = dict(**totals, seconds=seconds, wall_by_occurrence=times,
                                   full_s=total_s, tokens_s=totals["n"] / seconds,
                                   matches_raw=all(r["raw_difference"] is None for r in first),
                                   matches_fixed=all(r["fixed_difference"] is None for r in first))
        fast = min(CONTROLS, key=lambda arm: timings[arm]["seconds"])
        pooled[domain] = dict(arms=timings, control=fast,
            speedup=timings[fast]["seconds"] / timings["latest"]["seconds"],
            full_speedup=min(timings[arm]["full_s"] for arm in CONTROLS) / timings["latest"]["full_s"],
            vs_late=timings["late"]["seconds"] / timings["latest"]["seconds"],
            vs_true_history=timings["late_latest"]["seconds"] / timings["latest"]["seconds"],
            vs_raw=timings["raw"]["seconds"] / timings["latest"]["seconds"])
    return dict(documents=documents, by_domain=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    print(json.dumps(audit(parser.parse_args().input), allow_nan=False, indent=2))
