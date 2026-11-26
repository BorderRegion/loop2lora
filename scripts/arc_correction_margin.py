"""Audit whether shallow answer uncertainty selects useful additional recurrence on ARC."""

import argparse
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean

from logit_direction import digest, read


def auc(rows, positive):
    """Mann–Whitney probability with half credit for equal shallow scores."""
    grouped = {}
    for r in rows:
        counts = grouped.setdefault(-r["margin"], [0, 0])
        counts[0 if positive(r) else 1] += 1
    below = twice_area = positives = 0
    for _, (yes, no) in sorted(grouped.items()):
        twice_area += yes * (2 * below + no)
        below += no
        positives += yes
    return twice_area / (2 * below * positives)


def evaluate_rule(rows, fraction):
    folds = sorted({row["fold"] for row in rows})
    thresholds, groups = {}, []
    selected = {}
    for fold in folds:
        calibration = sorted(r["margin"] for r in rows if r["fold"] != fold)
        i = ceil(fraction * len(calibration))
        threshold = (calibration[i-1] + calibration[i]) / 2
        held = [r for r in rows if r["fold"] == fold]
        take = [r["margin"] <= threshold for r in held]
        rate = mean(take)
        thresholds[fold] = dict(threshold=threshold, held=len(held), selected=sum(take), calibration=len(calibration))
        delta = []
        for r, choice in zip(held, take, strict=True):
            selected[r["id"]] = choice
            delta.append((choice-rate) * r["change_in_correct"])
        groups.append(delta)
    n = len(rows)
    gains = sum(r["change_in_correct"] for r in rows if selected[r["id"]])
    ordinary = sum(r["four_correct"] for r in rows)
    fixed_deep = sum(r["eight_correct"] for r in rows)
    corrected = sum(r["change_in_correct"]==1 and selected[r["id"]] for r in rows)
    lost = sum(r["change_in_correct"]==-1 and selected[r["id"]] for r in rows)
    switched = sum(r["changed"] and selected[r["id"]] for r in rows)
    excess = sum(map(sum, groups))
    rng = Random(134)
    samples = sorted(sum(sum(rng.choices(g, k=len(g))) for g in groups)/n for _ in range(2000))
    use = sum(selected.values())/n
    report = dict(
        folds=thresholds, selected=sum(selected.values()), switched=switched, corrected=corrected, lost=lost,
        correct=ordinary+gains, accuracy=(ordinary+gains)/n,
        matched_random_expected_correct=ordinary+gains-excess, paired_excess_accuracy=excess/n,
        paired_excess_interval=[samples[49],samples[1949]], net_recovered=gains/(fixed_deep-ordinary),
        mean_core_passes=4+4*use, mean_coda_readouts=1+use,
    )
    return selected, report


def report(raw, baseline):
    records = read(raw)
    previous = json.loads(baseline.read_text())
    setup = records[0]
    if (records[-1]["kind"]!="complete" or setup["data_revision"]!="210d026faf9955653af8916fad021475a3f00453"
            or setup["sha256"]!="62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
            or setup["normalized"]!="option character length"):
        raise ValueError("changed ARC assessment")
    rows = []
    for q in records:
        if q["kind"] != "question":
            continue
        def scores(depth):
            return [s/n for s,n in zip(q["scores"][str(depth)],q["char_lengths"],strict=True)]
        a,b = scores(4),scores(8)
        order = sorted(range(len(a)), key=lambda i:(-a[i],i))
        current = order[0]
        deep = max(range(len(b)),key=b.__getitem__)
        gold = q["gold"]
        fold = int.from_bytes(hashlib.sha256(q["id"].encode()).digest()[:8],"big") % 5
        rows.append(dict(id=q["id"],fold=fold,options=len(a),gold=gold,shallow=current,deep=deep,
                         margin=a[order[0]]-a[order[1]],gold_rank=order.index(gold)+1,deep_rank=order.index(deep)+1,
                         changed=current!=deep,four_correct=current==gold,eight_correct=deep==gold,
                         change_in_correct=int(deep==gold)-int(current==gold)))
    rows.sort(key=lambda r:r["id"])
    n=len(rows)
    if (n!=1172 or n!=previous["n"] or len({r["id"] for r in rows})!=n or
            any(sum(r[key] for r in rows)!=previous["accuracy"]["acc_norm"][str(d)]["correct"]
                for d,key in ((4,"four_correct"),(8,"eight_correct")))):
        raise ValueError("missing IDs or different scores")
    helpful=[r for r in rows if r["change_in_correct"]==1]
    harmful=[r for r in rows if r["change_in_correct"]==-1]
    changed=[r for r in rows if r["changed"]]
    wrong=[r for r in rows if r["changed"] and r["change_in_correct"]==0]
    initial=sum(r["four_correct"] for r in rows)
    target=sum(r["eight_correct"] for r in rows)
    result=dict(
        n=n, four_correct=initial, eight_correct=target, changed=len(changed), new_correct=len(helpful), lost=len(harmful),
        wrong_to_other_wrong=len(wrong), shallow_gold_rank_among_new_correct=dict(sorted(Counter(r["gold_rank"] for r in helpful).items())),
        oracle_to_match_eight_accuracy=dict(min_continued=target-initial,mean_core=4+4*(target-initial)/n),
        oracle_to_match_eight_predictions=dict(min_continued=len(changed),mean_core=4+4*len(changed)/n),
        oracle_best_accuracy=(initial+len(helpful))/n,
        auc_for_small_gap=dict(answer_changes=auc(rows,lambda r:r["changed"]),
            becomes_correct=auc(rows,lambda r:r["change_in_correct"]==1),
            becomes_wrong=auc(rows,lambda r:r["change_in_correct"]==-1),
            correction_vs_harm=auc(helpful+harmful,lambda r:r["change_in_correct"]==1)),
        policies={}, inputs_sha256={str(p):digest(p) for p in (raw,baseline)}, data_revision=setup["data_revision"])
    if len(changed)!=len(helpful)+len(harmful)+len(wrong) or target-initial!=len(helpful)-len(harmful):
        raise ValueError("changes do not explain native accuracy")
    for name,fraction in (("quarter",.25),("half",.5)):
        decisions,policy=evaluate_rule(rows,fraction)
        result["policies"][name]=policy
        for r in rows:
            r["continue_"+name]=decisions[r["id"]]
    return rows,result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","baseline","decisions"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    rows,summary=report(a.raw,a.baseline)
    with a.decisions.open("w") as out:
        for r in rows:
            out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    summary["decisions_sha256"]=digest(a.decisions)
    print(json.dumps(summary,indent=2,allow_nan=False))
