"""Energy-weighted fraction of projected attention motion recovered in each depth interval."""

import argparse
import json
from pathlib import Path


def summarize(path):
    data = [json.loads(l) for l in path.read_text().splitlines()]
    if data[-1]["kind"] != "complete":
        raise ValueError("unfinished readout screen")
    rows = [r for r in data if r["kind"] == "probe"]
    result = {}
    groups = {"all": rows}
    for a, k in sorted({(r["anchor"], r["gap"]) for r in rows}):
        groups[f"a{a}_k{k}"] = [r for r in rows if (r["anchor"],r["gap"]) == (a,k)]
    for name, group in groups.items():
        sums = {a: sum(r["squared_error"][a] for r in group) for a in group[0]["squared_error"]}
        result[name] = {a: 1-v/sums["frozen"] for a, v in sums.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    print(json.dumps(summarize(p.parse_args().raw), indent=2, allow_nan=False))
