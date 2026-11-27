"""Fit a plateau followed by a linear tail and tabulate measured five-percent batch slack."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def fit(points, knee):
    xs = [max(0,w-knee) for w,_ in points]
    ys = [t for _,t in points]
    center, level = mean(xs), mean(ys)
    spread = sum((v-center)**2 for v in xs)
    slope = max(0, sum((x-center)*(y-level) for x,y in zip(xs,ys))/spread) if spread else 0
    intercept = level - slope*center
    error = sum((intercept+slope*x-y)**2 for x,y in zip(xs,ys))
    return error, knee, intercept, slope


def best(points):
    # The affine null must also extrapolate linearly if the leftmost width is held out.
    affine = fit(points,0)
    return min([affine]+[fit(points,w) for w,_ in points[1:-2]])


def diagnose(by_width, mode):
    ws = sorted(by_width)
    values = {w:[t[1] for t in by_width[w]["event_host_ms"][mode]] for w in ws}
    points = [(w,median(values[w])) for w in ws]
    _, knee, intercept, slope = best(points)
    three_knees = [best([(w,median(values[w][i::3])) for w in ws])[1] for i in range(3)]
    hinge_error = affine_error = 0.
    for i,(w,actual) in enumerate(points):
        training = points[:i]+points[i+1:]
        _, cut, a, b = best(training)
        hinge_error += (a+b*max(0,w-cut)-actual)**2
        _, cut, a, b = fit(training, 0)
        affine_error += (a+b*max(0,w-cut)-actual)**2
    ratio = (hinge_error/affine_error)**0.5 if affine_error else None
    within_plateau = all(t <= 1.05*points[0][1] for w,t in points if w<=knee)
    indices = [ws.index(k) if k else 0 for k in three_knees]
    stable = max(indices)-min(indices) <= 1
    # This is a descriptive fit criterion, separate from the per-dispatch admission rule.
    identified = knee != 0 and stable and within_plateau and ratio is not None and ratio<=0.8
    beyond = {w:max(v for v,tv in points if v>=w and tv<=1.05*t)-w for w,t in points}
    return dict(widths=ws, host_median_ms=[t for _,t in points], fit_break=knee,
                intercept_ms=intercept, tail_ms_per_position=slope, interleaved_breaks=three_knees,
                crossvalidated_rmse_ratio_to_affine=ratio, reported_plateau_end=knee if identified else None,
                extra_positions_within_five_percent_on_measured_grid=beyond,
                matches_fixture_at_widths=[w for w in ws if not by_width[w][f"{mode}_output_diff"]
                                           and not by_width[w][f"{mode}_kv_diff"]])


def main(args):
    rows = []
    sources = {}
    for path in args.curves:
        content = path.read_bytes()
        sources[path.name] = hashlib.sha256(content).hexdigest()
        records = [json.loads(s) for s in content.splitlines()]
        if records[-1]["kind"]!="complete":
            raise ValueError(f"no completed measurements in {path}")
        groups = {}
        for r in records:
            if r["kind"]!="price" or r["logical_w"]!=r["physical_w"]:
                continue
            policies = [r["policy"]]
            if r["logical_w"]==1 and r["policy"]=="packed":
                policies.append("native_linear")
            for policy in policies:
                group=(r["length"],r["stage"],policy,r["positions_per_kv"])
                groups.setdefault(group,{})[r["logical_w"]]=r
        for (length,stage,policy,q),prices in groups.items():
            if len(prices)<6:
                continue
            for mode in ("eager","graph"):
                if not all(len(r["event_host_ms"].get(mode,[]))>=20 for r in prices.values()):
                    continue
                rows.append(dict(file=path.name,model=records[0]["model"],depth=records[0]["depth"],
                                 length=length,stage=stage,policy=policy,per_history=q,mode=mode,
                                 **diagnose(prices,mode)))
    with args.output.open("x") as f:
        json.dump(dict(sources=sources,price="synchronized host medians, natural width",
                       criterion="interior break, three interleaved fits within one sampled width index, "
                                 "entire preceding plateau within 5% of first width and leave-one-width-out "
                                 "RMSE at most 80% of affine model",rows=rows),f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("curves",type=Path,nargs="+")
    main(p.parse_args())
