"""Rebuild fifth-pass block interactions, sign-prediction gates and cost from token tables."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean

from logit_direction import digest, read


NATIVES = ("native4", "native5", "native6", "native8")
SINGLES = ("mask1", "mask2", "mask4", "mask8")
PAST = tuple(f"past{i}" for i in range(4))
EXTRAS = ("motion", "past_motion", "cycle", "target_route")
ARMS = NATIVES + tuple(f"mask{i}" for i in range(16)) + PAST + EXTRAS


def interactions(arms):
    fields = [arms[f"mask{i}"]["margin"] for i in range(16)]
    ss = [0.] * 4
    total, shapley = 0., [0.] * 4
    for values in zip(*fields, strict=True):
        coeff = list(values)
        for i in range(4):
            for mask in range(16):
                if mask & (1 << i):
                    coeff[mask] -= coeff[mask ^ (1 << i)]
        if not isclose(sum(coeff), values[-1], abs_tol=1e-8):
            raise ValueError("factorial reconstruction differs")
        change = values[-1] - values[0]
        total += change*change
        for order in range(4):
            err = sum(coeff[m] for m in range(1, 16) if m.bit_count() > order+1)
            ss[order] += err*err
        for i in range(4):
            shapley[i] += sum(coeff[m]/m.bit_count() for m in range(1, 16) if m & (1 << i))
    if not isclose(sum(shapley), sum(fields[-1])-sum(fields[0]), abs_tol=1e-8):
        raise ValueError("Shapley attribution does not sum to the observed change")
    return dict(increment_ss=total, relative_error_sq_by_max_order=[e/total for e in ss] if total else None,
                signed_mean_shapley=[s/len(fields[0]) for s in shapley])


def signs(truth, estimates, indices):
    groups = {}
    for name, s in (("positive", 1), ("negative", -1)):
        p = [s*estimates[i] for i in indices if truth[i]*s > 0]
        groups[name] = dict(n=len(p), correct=sum(v > 0 for v in p), tie=sum(v == 0 for v in p))
    rates = [(g["correct"] + .5*g["tie"])/g["n"] for g in groups.values() if g["n"]]
    return dict(groups=groups, balanced_accuracy=mean(rates) if len(rates) == 2 else None)


def aggregate(data, ref, costs, budget):
    if data[-1]["kind"] != "complete" or ref[-1]["kind"] != "complete":
        raise ValueError("incomplete raw evidence")
    def docs(rows):
        return {(r["corpus"], r["i"]): r for r in rows if r["kind"] == "document"}
    old, panel = docs(ref), docs(data)
    routes = {(r["corpus"], r["i"]): r for r in data if r["kind"] == "routes"}
    observed = {(r["corpus"], r["i"], r["arm"]): r for r in data if r["kind"] == "arm"}
    native = {(r["corpus"], r["i"], r["arm"]): r for r in ref if r["kind"] == "arm"}
    if set(panel) != set(old) or set(panel) != set(routes) or len(observed) != len(panel)*len(ARMS):
        raise ValueError("document keys or number of interventions differs")
    corpora = {}
    fields = ("chosen", "kl", "margin", "nll")
    for corpus in sorted({c for c, _ in panel}):
        keys = sorted(key for key in panel if key[0] == corpus)
        merged = {a: {f: [] for f in fields} for a in ARMS}
        labels, selected, privileged = [], [], []
        for key in keys:
            doc, control, route = panel[key], old[key], routes[key]
            if (not all(doc[n] == control[n] for n in ("token_sha256", "labels", "seed"))
                    or not route["mixed_hidden_bitwise"] or not route["same_mask_endpoints"]):
                raise ValueError("panel identity or independent endpoint check failed")
            labels.extend(doc["labels"])
            for name in ARMS:
                r = observed[key + (name,)]
                if name in NATIVES:
                    anchor = native[key + ("bf"+name[6:],)]
                    if r["chosen"] != anchor["chosen"] or not isclose(mean(r["kl"]), anchor["kl"], abs_tol=1e-5):
                        raise ValueError("native arm differs")
                for field in fields:
                    if len(r[field]) != len(doc["labels"]):
                        raise ValueError("unpaired positions")
                    merged[name][field].extend(r[field])
            if [p[0] for p in doc["pair"]] != observed[key + ("native4",)]["chosen"]:
                raise ValueError("different shallow candidate pair")
            loss = [observed[key + (a,)]["kl"] for a in SINGLES]
            for i, (scores, real, target) in enumerate(zip(route["input_scores"], route["motion"], route["target_route"], strict=True)):
                if real != max(range(4), key=scores.__getitem__) or target != min(range(4), key=lambda j: loss[j][i]):
                    raise ValueError("route not supported by underlying scores")
            selected.extend(route["motion"])
            privileged.extend(route["target_route"])
        teacher = merged["native8"]["chosen"]
        baseline = merged["native4"]
        scores = {}
        for name, r in merged.items():
            matches = sum(p == y for p, y in zip(r["chosen"], teacher, strict=True))
            scores[name] = dict(kl=mean(r["kl"]), nll=mean(r["nll"]), teacher_top=matches,
                text_top=sum(p == y for p, y in zip(r["chosen"], labels, strict=True)),
                repairs=sum(p == y and a != y for p, a, y in zip(r["chosen"], baseline["chosen"], teacher, strict=True)),
                losses=sum(p != y and a == y for p, a, y in zip(r["chosen"], baseline["chosen"], teacher, strict=True)))
        kl4, kl5 = [scores[n]["kl"] for n in ("native4", "native5")]
        top4, top5 = [scores[n]["teacher_top"] for n in ("native4", "native5")]
        for r in scores.values():
            r["native5_kl_gain_fraction"] = (kl4-r["kl"])/(kl4-kl5)
            r["native5_top_gain_fraction"] = (r["teacher_top"]-top4)/(top5-top4)
        truth = [b-a for a, b in zip(baseline["margin"], merged["native5"]["margin"], strict=True)]
        idx = [i for i, (g, d) in enumerate(zip(baseline["margin"], truth, strict=True)) if g <= .5 and abs(d) >= .25]
        margin_sign = {}
        for name in (*SINGLES, *PAST, *EXTRAS, "mask15"):
            delta = [v-z for v, z in zip(merged[name]["margin"], merged["mask0"]["margin"], strict=True)]
            margin_sign[name] = signs(truth, delta, idx)
        pass_sign, pass_step = [], []
        for current, past in zip((*SINGLES, "motion"), (*PAST, "past_motion"), strict=True):
            rate, old_rate = (margin_sign[k]["balanced_accuracy"] for k in (current, past))
            if rate >= .65 and rate-old_rate >= .10:
                pass_sign.append(current)
            if scores[current]["native5_kl_gain_fraction"] >= .6 and scores[current]["native5_top_gain_fraction"] >= .5:
                pass_step.append(current)
        corpora[corpus] = dict(n=len(labels), documents=len(keys), hard_pair=len(idx), arms=scores, signs=margin_sign,
            qualifying_sign=pass_sign, qualifying_next_round=pass_step, interactions=interactions(merged),
            route_counts=dict(Counter(selected)), teacher_route_counts=dict(Counter(privileged)))
    if sum(p["n"] for p in corpora.values()) != data[-1]["positions"]:
        raise ValueError("wrong total positions")
    weights = data[0]["matrix_bytes"]
    c, fixed = costs["core_matrix_bytes"], budget["prelude_bytes"]+budget["coda_and_head_bytes"]
    component = sum(weights[k] for k in ("query", "attention_out", "ffn_up", "ffn_down"))
    one = weights["input_injection"]+component
    if component <= 0 or weights["full_ffn"] != 17920 or weights["hidden"] != 5280:
        raise ValueError("changed physical geometry")
    estimates = {str(n): {str(s): (fixed+n*c)/(fixed+4*c+s*one) for s in (1, 2)} for n in (5, 6, 8)}
    return dict(corpora=corpora, process_s=data[-1]["seconds"], injection=weights["input_injection"],
                one_block=component, one_extra_pass=one, zero_overhead_matrix_ratios=estimates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference", "cost", "fixed"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    data = read(a.data)
    if data[0]["reference_sha256"] != digest(a.reference):
        raise ValueError("different E114 reference")
    result = aggregate(data, read(a.reference), json.loads(a.cost.read_text()), json.loads(a.fixed.read_text())["matrix_budget"])
    result["inputs_sha256"] = {str(path): digest(path) for path in (a.data, a.reference, a.cost, a.fixed)}
    print(json.dumps(result, indent=2, allow_nan=False))
