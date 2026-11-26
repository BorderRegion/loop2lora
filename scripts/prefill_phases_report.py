"""Translate measured prefill device intervals into conditional whole-request opportunities."""

import argparse
import json
from pathlib import Path

from core_depth_report import read


def report(raw, baseline):
    run, ref = read(raw), read(baseline)
    if run[0]["revision"] != ref[0]["revision"] or run[0]["prefix"] != ref[0]["prefix"]:
        raise ValueError("different model or context")
    docs = {r["name"]:r for r in ref if r["kind"]=="document"}
    books = {}
    for row in (r for r in run if r["kind"]=="document"):
        old = docs[row["name"]]
        if row["token_sha256"] != old["token_sha256"] or row["char_offset"] != old["char_offset"]:
            raise ValueError("unmatched document")
        if not row["valid"]:
            books[row["name"]] = dict(valid=False, control_s=row["control_s"], instrumented_s=row["timed_s"])
            continue
        slices, loops = row["device_ms"], row["loop_ms"]
        if len(slices)!=96 or len(loops)!=4 or old["output"][0]!=row["top"]:
            raise ValueError("incomplete control")
        by_depth = [{key:sum(r[key] for r in slices[j*24:(j+1)*24])/1000
                     for key in ("layer","attention","aggregate","ffn")} for j in range(4)]
        named = dict(late_aggregate=sum(c["aggregate"] for c in by_depth[1:]),
                     late_entire_attention=sum(c["attention"] for c in by_depth[1:]),
                     late_ffn=sum(c["ffn"] for c in by_depth[1:]),
                     middle_two_loops=sum(loops[1:3])/1000, late_three_loops=sum(loops[1:])/1000)
        total, prefill = old["total_s"], old["prefill_s"]
        required = total*(1-1/1.3)
        cases = {}
        for name, seconds in named.items():
            amount = prefill*seconds/row["timed_s"]
            cases[name] = dict(device_s=seconds, normalized_s=amount, prefill_fraction=amount/prefill,
                               whole_request_free_ratio=total/(total-amount),
                               minimum_fraction_to_save_at_1_3=required/amount,
                               max_replacement_s_at_1_3=amount-required)
        books[row["name"]] = dict(valid=True, control_s=row["control_s"], instrumented_s=row["timed_s"],
                                  complete_request_s=total, required_saving_at_1_3=required, cases=cases,
                                  by_depth_device_s=by_depth)
    recorded = [r for r in run if r["kind"]=="document"]
    if not recorded or (len(recorded)==1 and recorded[0]["valid"] and recorded[0]["seconds"]<=55):
        raise ValueError("unexpected number of books")
    if run[-1]["seconds"]>90:
        raise ValueError("budget exceeded")
    return dict(revision=run[0]["revision"],books=books,seconds=run[-1]["seconds"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","baseline"):
        parser.add_argument(name,type=Path)
    print(json.dumps(report(**vars(parser.parse_args())),indent=2))
