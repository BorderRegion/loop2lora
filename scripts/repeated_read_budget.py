"""Price a repeated gather, its intermediate materialization, and partial FFN refresh."""

import argparse
import json
from math import isclose
from pathlib import Path


def budgets(folder):
    def read(rel):
        return json.loads((folder / rel).read_text())

    geo, single, serving = (read(path) for path in
                            ("046/bounds.json", "107/summary.json", "109/summary.json"))
    if len({s["revision"] for s in (geo, single, serving)}) != 1 or not single["micro"]["exact"]:
        raise ValueError("incompatible timing and byte measurements")
    weight = 4*(geo["per_loop_attention_matrices"] + geo["per_loop_ffn_matrices"]) + geo["head_bytes"]
    payload = geo["per_loop_kv_used"]
    directory = geo["first_loop_key_directory"]
    code_ratio = (64/2 + 2)/(64*2)  # 64 four-bit entries and a BF16 scale per 64 channels
    if not isclose(weight+4*payload+directory, geo["reference_bytes"]):
        raise ValueError("wide reference does not match its components")
    one = single["arms"]["fused"]["median_last_56_ms"]
    three = serving["timing"]["packed3"]["ms_per_step"]
    fixed3 = serving["timing"]["packed3"]["tokens_s"]
    if not isclose(3000/three, fixed3):
        raise ValueError("different three-lane reference")
    stages = {}
    for b, elapsed in ((1, one), (2,serving["timing"]["packed2"]["ms_per_step"]), (3,three)):
        required = weight + b*(directory + 4*payload + 2*payload*code_ratio)
        temp = b*2*4*payload  # one BF16 write and read at four consumers
        reclaim = 24*b*single["micro"]["ms"]["fused"]
        stages[b] = dict(matched_step_ms=elapsed, required_bytes=required, ephemeral_write_read_bytes=temp,
                         materialized_to_streaming_bytes_ratio=(required+temp)/required,
                         full_cache_hit_bytes_ratio=1., micro_estimate_removed_ms=reclaim,
                         projected_free_last_gather_speed=elapsed/(elapsed-reclaim),
                         staged_prefix_bytes_if_kept_all_layers_per_lane=24*16*4096*128*2*2)
    fourth = {}
    for factor in (1.,1.15,1.20,1.30):
        limit = 4000/(factor*fixed3)
        fourth[factor] = dict(step_limit_ms=limit, allowance_above_three_ms=limit-three)
    hug = read("002/bounds.json")
    geometry = {}
    for name,row in hug["lengths"].items():
        geometry[name] = {}
        for share,label in ((1.,"all_three"),(1/3,"down_only")):
            saved = row["estimated_ms_per_round"]*10*.75*hug["ffn_fraction"]*share
            candidate = row["full_ms"]-saved
            geometry[name][label] = dict(equivalent_rounds=16-10*.75*hug["ffn_fraction"]*share,
                                          no_overhead_ms=candidate, speed=row["full_ms"]/candidate,
                                          extra_budget_for_1_30_ms=row["full_ms"]/1.30-candidate)
            if share == 1.:
                geometry[name][label]["vs_quality_matched_native"] = {
                    depth:(row["estimated_fixed_ms"]+depth*row["estimated_ms_per_round"])/candidate
                    for depth in (11,12,14,15)
                }
                geometry[name][label]["quality_matched_extra_budget_ms"] = {
                    f"native{depth}_at_{target}":(row["estimated_fixed_ms"]+
                        depth*row["estimated_ms_per_round"])/target-candidate
                    for depth,target in ((14,1.2),(15,1.3))
                }
    return dict(ouro_revision=geo["revision"], ouro_warm=stages, four_lanes_vs_packed_three=fourth,
                observed_second_to_third_ms=three-serving["timing"]["packed2"]["ms_per_step"],
                huginn_short=geometry)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    print(json.dumps(budgets(p.parse_args().evidence), indent=2))
