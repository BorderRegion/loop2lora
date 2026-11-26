"""Audit identical causal work and the crossed readout/depth comparison."""

import argparse
import json
from pathlib import Path

from core_depth_report import read
from observable_history_report import paired_scores


def report(raw, panel, model_manifest):
    rows = read(raw)
    pin = json.loads(panel.read_text())
    books = sorted(pin["books"], key=lambda r:int(r["size"]), reverse=True)
    setup = rows[0]
    if (pin["seed"] != 84001 or len(books) != 2 or setup["prefix"] != 32704
            or setup["revision"] != json.loads(model_manifest.read_text())["revision"]
            or rows[-1]["seconds"] > 225):
        raise ValueError("different experiment")
    result = dict(revision=setup["revision"], seconds=rows[-1]["seconds"], books={})
    names = ("visible_global", "visible_bands", "future_global", "future_bands")
    for doc in (r for r in rows if r["kind"] == "document"):
        i = doc["i"]
        if doc["name"] != books[i]["name"] or len(doc["labels"]) != 64:
            raise ValueError("different book or continuation")
        local = [r for r in rows if r.get("i") == i]
        end = next(r["seconds"] for r in local if r["kind"] == "document_complete")
        addr = next(r for r in local if r["kind"] == "addresses")
        arms = {r["arm"]:r for r in local if r["kind"] == "arm"}
        if set(arms) != {"native", "two", "three", *names}:
            raise ValueError("missing crossed condition or control")
        scores = {a:paired_scores(r, arms["native"]) for a,r in arms.items()}
        base = addr["selectors"]["visible_global"]["blocks"][0]
        for name in names:
            info = addr["selectors"][name]
            for group, blocks in enumerate(info["blocks"]):
                if (blocks != sorted(set(blocks)) or len(blocks)*64 != setup["keep"]
                        or blocks[0] != 0 or blocks[-1] != setup["prefix"]//64-1
                        or sum((64*b+j+1) for b in blocks for j in range(64)) != addr["pairs_per_layer"]):
                    raise ValueError("unmatched causal work")
                if info["common_to_reference"][group] != len(set(base)&set(blocks)):
                    raise ValueError("misreported address overlap")
                if group and info["common_to_next"][group-1] != len(set(info["blocks"][group-1])&set(blocks)):
                    raise ValueError("misreported layer overlap")
            signal, mode = name.split("_")
            per_layer = addr[signal+"_scores"]
            for j, b in enumerate(info["bounds"]):
                group = per_layer[2*j:2*j+2] if mode == "bands" else per_layer
                value = sum(layer[x] for layer in group for x in info["blocks"][j][1:-1])
                if abs(b["interior_mass"]-value)>1e-7 or b["interior_mass_upper"]+1e-7<value:
                    raise ValueError("bad mass certificate")
            scores[name]["worst_interior_mass_ratio"] = min(b["interior_mass"]/b["interior_mass_upper"]
                                                             for b in info["bounds"])
            scores[name]["common_to_reference"] = info["common_to_reference"]
            scores[name]["common_to_next"] = info["common_to_next"]
        for signal in ("visible", "future"):
            a, b = scores[signal+"_global"], scores[signal+"_bands"]
            b["relative_kl_reduction_vs_global"] = 1-b["kl"]/a["kl"]
        result["books"][doc["name"]] = dict(arms=scores, seconds=end, pairs_per_layer=addr["pairs_per_layer"])
    first = result["books"][books[0]["name"]]
    if (len(result["books"])==1) != (first["seconds"]>106):
        raise ValueError("first-book resource decision inconsistent")
    if len(result["books"]) == 2:
        for signal in ("visible", "future"):
            arms = [r["arms"][signal+"_bands"] for r in result["books"].values()]
            changes = [r["relative_kl_reduction_vs_global"] for r in arms]
            result[signal+"_qualifies"] = all(r["passes"] for r in arms) and (
                min(changes)>=.2 or max(changes)>=.4 and min(changes)>=-.05)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "panel", "model_manifest"):
        p.add_argument(key, type=Path)
    print(json.dumps(report(**vars(p.parse_args())), indent=2))
