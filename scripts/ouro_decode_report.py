"""Summarize synchronized Ouro decode samples at fixed history contents and position."""

import argparse
import json
from pathlib import Path
from statistics import median


def report(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"]!="complete":
        raise ValueError("unfinished timing")
    setup = rows[0]
    out = {}
    for length in setup["lengths"]:
        runs = {}
        for backend in ("eager","sdpa"):
            selected = [r for r in rows if r.get("length")==length and r.get("backend")==backend]
            check, = [r for r in selected if r["kind"]=="duplicate_check"]
            times = {}
            for arm in ("full4","half4","full2"):
                samples = sorted((r["trial"],r["ms"]) for r in selected if r.get("arm")==arm)
                if [i for i,_ in samples]!=list(range(setup["trials"])):
                    raise ValueError("incomplete arm")
                times[arm] = median(ms for _,ms in samples)
            runs[backend] = dict(median_ms=times,half_read_ratio=times["full4"]/times["half4"],
                                 half_depth_ratio=times["full4"]/times["full2"],
                                 half_read_ms_saved=times["full4"]-times["half4"],
                                 half_read_extra_ms_for_1_3=times["full4"]/1.3-times["half4"],
                                 half_depth_extra_ms_for_1_5=times["full4"]/1.5-times["full2"],
                                 four_round_kl=check["kl"],same_top=check["reference_top"]==check["other_top"])
        faster = min(runs,key=lambda name:runs[name]["median_ms"]["full4"])
        out[length] = dict(faster_full_backend=faster,backends=runs)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2,allow_nan=False))
