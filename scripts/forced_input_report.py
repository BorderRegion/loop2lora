"""Price fixed injection schedules against ordinary compressed and native depths."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from logit_direction import digest, read
from source_additivity import affordable_kl, min_cost


def main(args):
    start = perf_counter()
    records = read(args.run)
    fits = {r["base"]:r for r in records if r["kind"]=="fit"}
    if (records[-1]["kind"]!="complete" or records[-1]["positions_sha256"]!=digest(args.rows)
            or records[0]["references"].get(str(args.protocol))!=digest(args.protocol)):
        raise ValueError("incomplete run or changed protocol")
    rows = np.load(args.rows, allow_pickle=False)
    arms = [k.split("__")[0] for k in rows.files if k.endswith("__kl")]
    prices = json.loads(args.prices.read_text())["prices"]
    per_loop = (prices["bf16_6"]-prices["bf16_4"])//2
    if prices["bf16_4"]+4*per_loop!=prices["bf16_8"]:
        raise ValueError("loop matrix geometry changed")
    scale_bytes = 4*(2*2*records[0]["width"]+4)
    price = {f"native{d}":prices["bf16_4"]+(d-4)*per_loop for d in (4,5,6,8)}
    for name in (a for a in arms if a not in price):
        base, policy = name.split("_")
        gain = [1]*4 if policy=="unit" else fits[base]["gains"][policy]
        price[name] = price["native4"] + (scale_bytes if any(x!=1. for x in gain) else 0)
    controls = [f"native{d}" for d in (4,5,6,8)]+["merged_unit"]
    simple = [f"{b}_{m}" for b in fits for m in ("constant","trend")]
    all_four = [n for n in arms if "_" in n]
    # Post-run attribution. The unregularized quadratic is a local diagnostic.
    local_gain = {}
    for base, row in fits.items():
        g, H = np.array(row["gradient"]), np.array(row["fisher"])
        basis = {"constant":np.ones((4,1)), "trend":np.column_stack((np.ones(4),np.linspace(-1,1,4))),
                 "phase":np.eye(4)}
        local_gain[base] = {}
        for name, X in basis.items():
            if np.linalg.eigvalsh(X.T@H@X).min()<=0:
                raise ValueError("singular local Fisher")
            reduced_g = X.T @ g
            local_gain[base][name] = float(.5*reduced_g @ np.linalg.solve(X.T@H@X,reduced_g))
    report = {}
    for domain in ("wiki_test","pg19"):
        mask = rows["domain"]==domain
        metrics = {}
        for name in arms:
            d = {k:rows[f"{name}__{k}"][mask] for k in ("kl","nll","top")}
            metrics[name] = dict(kl=float(np.mean(d["kl"],dtype=np.float64)),
                                 nll=float(np.mean(d["nll"],dtype=np.float64)),
                                 matches=int(np.sum(d["top"]==rows["native8__top"][mask])))
        def frontier(names):
            return sorted((price[n],metrics[n]["kl"]) for n in names)
        fixed = frontier(controls+simple)
        # For positive target budgets all referenced 4-step costs are strictly below budget.
        decisions = {}
        for arm in ("stock_phase","merged_phase"):
            cost = price[arm]
            q = metrics[arm]["kl"]
            ratio = min_cost(q,fixed)/cost
            decisions[arm] = dict(vs_native_and_merged=min_cost(q,frontier(controls))/cost,
                                  vs_all_controls=ratio, kl_needed_1_15=affordable_kl(1.15*cost,fixed),
                                  nll_better_than_merged=metrics[arm]["nll"]<metrics["merged_unit"]["nll"],
                                  passes=ratio>=1.15 and metrics[arm]["nll"]<metrics["merged_unit"]["nll"])
        def oracle(names):
            return float(np.stack([rows[n+"__kl"][mask] for n in names]).min(0).mean(dtype=np.float64))
        simple_oracle = oracle(["native4","merged_unit"]+simple)
        phase_oracle = oracle(all_four)
        priced_oracles = sorted(fixed+[(price["native4"],simple_oracle)])
        candidate = rows["merged_phase__top"][mask]
        teacher = rows["native8__top"][mask]
        paired = {}
        for arm in ("merged_unit","merged_trend","merged_reverse"):
            control = rows[arm+"__top"][mask]
            delta = rows[arm+"__kl"][mask] - rows["merged_phase__kl"][mask]
            doc = rows["document"][mask]
            means = np.array([delta[doc==i].mean(dtype=np.float64) for i in np.unique(doc)])
            rng = np.random.default_rng(180300)
            draws = rng.choice(means,(4096,len(means)),replace=True).mean(1)
            paired[arm] = dict(returned_to_teacher=int(((control!=teacher)&(candidate==teacher)).sum()),
                               lost_teacher=int(((control==teacher)&(candidate!=teacher)).sum()),
                               switch_between_other_choices=int(((control!=teacher)&(candidate!=teacher)&(candidate!=control)).sum()),
                               documents_improved=int((means>0).sum()),documents=len(means),
                               mean_kl_reduction=float(means.mean()),
                               paired_document_interval=np.quantile(draws,[.025,.975]).tolist())
        report[domain] = dict(positions=int(mask.sum()),metrics=metrics,decision=decisions,
                              posthoc_merged_phase_pairs=paired,
                              simple_menu_oracle_kl=simple_oracle,all_four_step_menu_oracle_kl=phase_oracle,
                              free_choice_ratio_vs_fixed=min_cost(phase_oracle,fixed)/price["native4"],
                              free_choice_ratio_vs_four_step_control_oracle=min_cost(phase_oracle,priced_oracles)/price["native4"])
    summary = dict(model_revision=records[0]["model_revision"],prices=price,scale_bytes=scale_bytes,
                   local_quadratic_unrestricted_train_kl_reduction=local_gain,
                   fits={b:r["gains"] for b,r in fits.items()},domains=report,
                   passes=[a for a in ("stock_phase","merged_phase") if all(x["decision"][a]["passes"] for x in report.values())],
                   hashes={str(p):digest(p) for p in (args.run,args.rows,args.prices,args.protocol,Path(__file__))},
                   seconds=perf_counter()-start)
    print(json.dumps(summary,allow_nan=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","rows","prices","protocol"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
