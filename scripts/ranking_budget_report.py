"""Account for one-time ranking and two replaced attention intervals in a complete request."""

import argparse
import json
from pathlib import Path

from anchor_partitions_report import index_sizes
from core_depth_report import read


def report(raw,phases,requests,device):
    rows=read(raw)
    events,latency,machine=(json.loads(p.read_text()) for p in (phases,requests,device))
    setup=rows[0]
    if setup["revision"]!=events["revision"] or setup["revision"]!=latency["revision"] or setup["layer"]!=6:
        raise ValueError("different model or layer")
    n=setup["prefix"]
    measured=[r for r in rows if r["kind"]=="rank"]
    checked=[r for r in rows if r["kind"]=="check"]
    if len(measured)!=2 or [r["start"] for r in checked]!=[4096,12288,20480,31744]:
        raise ValueError("incomplete ranking measurements")
    size=index_sizes(n)
    for row in measured:
        if row["compact_bytes"]*24!=size["query_u16_bytes"]:
            raise ValueError("index did not span the same number of causal blocks")
    if any(r["selected_overlap"]<.97 or r["retained_mass_ratio"]<.999 for r in checked):
        raise ValueError("ranking did not preserve the original support")
    if rows[-1]["kind"]!="complete" or rows[-1]["seconds"]>90:
        raise ValueError("budget exceeded")
    best=min(measured,key=lambda r:r["wall_s"])
    speed=machine["advertised_bandwidth_decimal_GB_per_second"]*1e9
    pairs=sum(max(0,t//256*256-16) for t in range(n))*16*24
    remote_words=size["query_u16_bytes"]//2*8
    bytes_kv=remote_words*128*2*2
    ledger=dict(causal_far_query_key_pairs=pairs,bandwidth_gb_s=speed/1e9,
                bf16_rank_score_write_plus_read_floor_s=pairs*4/speed,
                fp32_rank_score_write_plus_read_floor_s=pairs*8/speed,
                selected_kv_expanded_bytes_per_use=bytes_kv,
                selected_kv_expanded_write_read_floor_s_per_use=2*bytes_kv/speed)
    budgets={}
    for (reference,pre),(book,request) in zip(events["books"].items(),latency["books"].items(),strict=True):
        # Matched layout and shape. The timing and request books have different natural text.
        if not pre["valid"] or not {"three","native"}<=set(request["quality_eligible"]):
            raise ValueError("missing matched strong reference")
        saving=sum(depth["aggregate"] for depth in pre["by_depth_device_s"][1:3])*pre["control_s"]/pre["instrumented_s"]
        three=request["arms"]["three"]["total_s"]
        native=request["arms"]["native"]["total_s"]
        floor=three-saving
        budget=min(three/1.1,native/1.3)-floor
        budgets[book]=dict(phase_reference=reference,original_three_s=three,original_four_s=native,
                           two_aggregates_s=saving,floor_if_free_s=floor,free_vs_three=three/floor,
                           free_vs_four=native/floor,all_replacement_budget_s=budget,
                           all_replacement_budget_ms_per_layer=budget*1000/24)
    allowance=min(r["all_replacement_budget_s"] for r in budgets.values())/24
    return dict(revision=setup["revision"],native_attention_s=min(rows[1]["seconds"]),budgets=budgets,
                ledger=ledger,rank=best,measured_rank_times_tight_layer_budget=best["wall_s"]/allowance,
                measured_selection_times_tight_layer_budget=best["selection_s"]/allowance,
                rank_within_budget=best["wall_s"]<=allowance,
                union=[dict(start=r["start"],amplification=r["union_per_query_support"]) for r in checked],
                seconds=rows[-1]["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","phases","requests","device"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
