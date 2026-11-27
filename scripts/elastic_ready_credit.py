"""Price the most favorable release buffer and prefill head start for an unchanged joint decode trace."""

import argparse
import json
from pathlib import Path

from elastic_block_report import read_log, sha


def credit(clocks, interval):
    if clocks[0] != 0 or list(clocks) != sorted(clocks):
        raise ValueError("expected in-order suffix readiness from a common first receipt")
    deficit = [t-index*interval for index, t in enumerate(clocks)]
    required = max(deficit)
    # Independent backward construction of an attainable release schedule. Each next
    # receipt forces its predecessor to be released no earlier than next minus one ITL.
    paced = list(clocks)
    for i in range(len(paced)-2, -1, -1):
        paced[i] = max(paced[i], paced[i+1]-interval)
    if paced[0] != required or any(not 0 <= b-a <= interval for a,b in zip(paced, paced[1:])):
        raise ValueError("backward release schedule does not attain the algebraic bound")
    overdue = [i for i in range(1,len(clocks)) if clocks[i]-clocks[i-1]>interval]
    return dict(minimum_credit_ns=required, binding_suffix_index=deficit.index(required),
                actual_late_indices=overdue)


def main(args):
    manifest = Path("evidence/207/trace-prompts.json")
    bounds = Path("evidence/207/ouro-prefill-deadline-bound.json")
    rows = {r["row"]:r for r in json.loads(manifest.read_bytes())["requests"]}
    table = next(p["deadline_table"] for p in json.loads(bounds.read_bytes())["panels"] if p["model"]=="ouro")
    details, best = [], []
    for path in args.runs:
        data = read_log(path)
        if data[0]["manifest_sha256"] != sha(manifest) or data[-1]["kind"]!="complete":
            raise ValueError("unexpected trace")
        refs = {r["row"]:r for r in data if r["kind"]=="reference"}
        for k,r in enumerate(data):
            if r["kind"] == "arm":
                if r["failures"]:
                    continue
                lanes = [(c["row"],c["words"],c["delivery_ns"]) for c in r["lanes"]]
                policy = r["arm"]
            elif r["kind"] == "service":
                checks = data[k+1:k+1+len(r["clients"])]
                if any(c["kind"]!="audit" or not c["matched"] for c in checks):
                    continue
                lanes = [(c["row"],c["words"],[0,*c["deliveries_ns"]]) for c in r["clients"]]
                policy = f"{r['policy']}-{r['shallow_width']}"
            else:
                continue
            if len(lanes)!=2 or any(w!=refs[i]["words"] or len(t)!=len(w) for i,w,t in lanes):
                raise ValueError("trace lacks a verified two-client target")
            for horizon in (15, 23):
                if min(len(ts)-1 for _,_,ts in lanes)<horizon:
                    continue
                clients = []
                for row, _, ts in lanes:
                    d = min((v for v in table if v["depth"]==4 and v["slo"]==rows[row]["slo"]
                             and v["upper"]>=refs[row]["length"]), key=lambda v:v["upper"])
                    c = credit(ts[:horizon+1], d["itl_ns"])
                    clients.append(dict(row=row, ttft_ns=d["ttft_ns"], itl_ns=d["itl_ns"], **c))
                details.append(dict(file=str(path), panel=r["panel"], horizon=horizon, order=r["order"], policy=policy,
                                    oracle=policy.startswith("oracle"), clients=clients,
                                    actual_passing=sum(not c["actual_late_indices"] for c in clients),
                                    optimistic_passing=sum(c["minimum_credit_ns"]<=c["ttft_ns"] for c in clients),
                                    largest_deficit_ns=max(c["minimum_credit_ns"]-c["ttft_ns"] for c in clients)))
    for panel, horizon in sorted({(r["panel"],r["horizon"]) for r in details}):
        for include_oracles in (False, True):
            choices = [r for r in details if (r["panel"],r["horizon"])==(panel,horizon) and
                       (include_oracles or not r["oracle"])]
            row = min(choices, key=lambda r:(-r["optimistic_passing"],r["largest_deficit_ns"]))
            closest = min(choices, key=lambda r:r["largest_deficit_ns"])
            best.append(dict(panel=panel,horizon=horizon,include_oracles=include_oracles,
                             candidates=len(choices),best_real_count=max(r["actual_passing"] for r in choices),
                             best_buffered_count=row["optimistic_passing"],witness=row,closest_to_both=closest))
    result = dict(manifest_sha256=sha(manifest), deadline_sha256=sha(bounds),
                  sources={str(p):sha(p) for p in args.runs}, best=best, runs=details,
                  scope="Fixed two-client readiness clocks. Independently donate the entire TTFT to each "
                        "stream, zero prefill cost, arbitrary lossless output pacing. Changes of execution "
                        "order, checks or initial computed cells are outside this fixed-clock relaxation.")
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("runs",type=Path,nargs="+")
    main(parser.parse_args())
