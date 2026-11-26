"""Bound additional prompt and capacity wins against the measured four-bit baseline."""

import argparse
import json
from pathlib import Path

from core_depth_report import read


def report(packed_path,fused_path,serving_path,depth_path):
    packed,fused,serving=[json.loads(p.read_text()) for p in (packed_path,fused_path,serving_path)]
    raw=read(depth_path)
    revision=raw[0]["revision"]
    if any(r["revision"]!=revision for r in (packed,fused,serving)):
        raise ValueError("different checkpoint")
    doc=next(r for r in raw if r["kind"]=="document" and r["i"]==0)
    depth={r["arm"]:r for r in raw if r["kind"]=="arm" and r["i"]==0}
    measured=packed["books"][doc["name"]]
    c=fused["arms"]["fused"]
    two=depth["two"]["build_s"]
    if c["cache_bytes"]!=measured["packed"]["cache_bytes"]:
        raise ValueError("different packed histories")
    covered=c["total_s"]-c["build_s"]+two
    saved=c["build_s"]-two
    if abs(c["total_s"]-covered-saved)>1e-8:
        raise ValueError("inconsistent latency budget")
    cold=dict(measured_64_s=c["total_s"],zero_extra_64_s=covered,max_64=c["total_s"]/covered,
              max_64_vs_ordinary_three=depth["three"]["total_s"]/covered,
              saved_builder_s=saved,budget_s={str(t):c["total_s"]/t-covered for t in (1.1,1.2,1.3)},
              budget_vs_ordinary_three_s={str(t):depth["three"]["total_s"]/t-covered for t in (1.1,1.2,1.3)})
    extrapolated={}
    for count in (16,64,128,256,512):
        rest=c["first_s"]+c["directory_s"]+(count-1)*c["median_last_56_ms"]/1000
        extrapolated[str(count)]=(c["build_s"]+rest)/(two+rest)
    cap=serving["device_bytes"]
    base=measured["physical_base_bytes"]
    one=c["cache_bytes"]
    capacity={"card_bytes":cap,"two_planes_per_request":base,"four_two_planes":4*base,
              "max_if_only_two_planes":cap//base,"three_packed_payload":3*one}
    dirs=serving["directories"]["packed"]
    if len(dirs)==3:
        ready=dirs[-1]["allocated"]
        directory=sum(r["bytes"] for r in dirs)
        other=ready-3*one-directory
        if other<=0 or len(set(r["bytes"] for r in dirs))!=1:
            raise ValueError("inconsistent steady footprint")
        per_four=(cap-other-4*dirs[0]["bytes"])//4
        capacity.update(other_fixed_bytes=other,bytes_per_directory=dirs[0]["bytes"],
                        optimistic_bytes_per_request_at_four=per_four,required_drop_per_request=one-per_four,
                        required_drop_fraction=1-per_four/one,required_drop_if_third_free=base-per_four)
    return dict(revision=revision,book=doc["name"],cold=cold,extrapolated_max=extrapolated,capacity=capacity)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("packed","fused","serving","depth"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    print(json.dumps(report(a.packed,a.fused,a.serving,a.depth),indent=2,allow_nan=False))
