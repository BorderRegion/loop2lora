"""Score the delayed responses against exact native recomputation and equally deep histories."""

import argparse
import json
from pathlib import Path
from statistics import mean

from logit_direction import digest, read
from observed_successors_report import interval

ACTUAL = ("fifth_deep_history", "provisional", "identity", "fifth_replay", "fresh_replay")
NATIVE = ("native4", "native5", "native6", "native8")
ARMS = NATIVE + ACTUAL + ("same_input", "terminal", "sub_layers", "reversed", "past_projection",
                           "priv_attention", "priv_ffn")


def report(raw_file, reference, protocol, cost_file):
    raw, previous = read(raw_file), read(reference)
    if (raw[-1].get("positions") != 3584 or raw[0]["reference_sha256"] != digest(reference)
            or raw[0]["protocol_sha256"] != digest(protocol)):
        raise ValueError("source identities or completion differ")
    costs = json.loads(cost_file.read_text())["corpora"]
    native = {(r["corpus"], r["i"], r["arm"]): r for r in previous
              if r["kind"] == "arm" and r["arm"] in NATIVE}
    source_docs = {(r["corpus"], r["i"]): r for r in previous if r["kind"] == "document"}
    docs = {(r["corpus"], r["i"]): r for r in raw if r["kind"] == "document"}
    measured = {(r["corpus"], r["i"], r["arm"]): r for r in raw if r["kind"] == "arm"}
    diag = {(r["corpus"], r["i"]): r for r in raw if r["kind"] == "diagnostic"}
    if (set(docs) != set(diag) or set(docs) != set(source_docs) or len(docs) != 24
            or len(measured) != len(docs) * len(ARMS)
            or len(raw) != 2 + len(docs) * (len(ARMS) + 2)):
        raise ValueError("missing, duplicate or unexpected documents or readouts")
    for key, doc in docs.items():
        if any(doc[field] != source_docs[key][field] for field in ("token_sha256", "pair", "labels", "seed")):
            raise ValueError("stored sequences differ")
        for a in ARMS:
            r = measured[(*key, a)]
            if any(len(r[name]) != len(doc["labels"]) for name in ("kl", "nll", "kl6", "chosen", "margin")):
                raise ValueError("incomplete positions")
            if min(min(r["kl"]), min(r["kl6"])) < -1e-5:
                raise ValueError("negative KL")
            if a in NATIVE:
                prior = native[(*key, a)]
                for name in ("kl", "nll", "chosen", "margin"):
                    if max(abs(x-y) for x, y in zip(r[name], prior[name], strict=True)) > 1e-5:
                        raise ValueError("native comparison differs")
    corpora = {}
    for corpus in ("wiki_test", "pg19"):
        keys = sorted(key for key in docs if key[0] == corpus)
        def column(arm, field):
            return [x for key in keys for x in measured[(*key, arm)][field]]

        teacher = column("native8", "chosen")
        n = len(teacher)
        text = [v for key in keys for v in docs[key]["labels"]]
        baseline = column("native5", "chosen")
        stats = {}
        for arm in ARMS:
            chosen = column(arm, "chosen")
            improved = sum(y == a and y != b for y, a, b in zip(teacher, chosen, baseline, strict=True))
            lost = sum(y != a and y == b for y, a, b in zip(teacher, chosen, baseline, strict=True))
            stats[arm] = dict(kl=mean(column(arm, "kl")), nll=mean(column(arm, "nll")),
                              kl6=mean(column(arm, "kl6")), teacher_matches=sum(x == y for x,y in zip(chosen, teacher)),
                              text_matches=sum(x == y for x,y in zip(chosen, text)),
                              fixed_vs_fifth=improved, lost_vs_fifth=lost)
        strongest = min((*ACTUAL, "native5"), key=lambda a: stats[a]["kl"])
        def comparison(arm, control, field):
            values = [mean(measured[(*key, arm)][field])-mean(measured[(*key, control)][field]) for key in keys]
            return dict(difference=mean(values), paired_document_95=interval(values))
        pairs = {}
        for arm, control in (("sub_layers", strongest), ("sub_layers", "fresh_replay"), ("sub_layers", "reversed"),
                             ("sub_layers", "terminal"), ("sub_layers", "native6"), ("fresh_replay", "fifth_replay"),
                             ("fresh_replay", "fifth_deep_history"), ("provisional", "fifth_deep_history"),
                             ("terminal", "fresh_replay"), ("past_projection", "fresh_replay"),
                             ("priv_attention", "fresh_replay"), ("priv_ffn", "fresh_replay"),
                             ("same_input", "native6")):
            pairs[f"{arm} minus {control}"] = comparison(arm, control, "kl")
        energy = {field:sum(sum(diag[k][field]) for k in keys)
                  for field in ("hidden_error", "projected", "terminal_error", "branch_error")}
        audits = [e for k in keys for e in diag[k]["independent_attention_errors"] or []]
        b = stats["native6"]
        s = stats["sub_layers"]
        go = (s["kl"] <= stats[strongest]["kl"] - .020 and s["kl"] < stats["reversed"]["kl"]
              and s["kl"] <= b["kl"] + .015 and s["nll"] <= b["nll"] + .05
              and s["teacher_matches"] >= b["teacher_matches"] - n * .01)
        corpora[corpus] = dict(positions=n, methods=stats, strongest_observed_control=strongest, gate=go,
                             paired_kl=pairs, diagnostics=dict(max_attention_delta_error=max(e["delta"] for e in audits),
                                 max_attention_output_error=max(e["output"] for e in audits),
                                 checked_attention_queries=len(audits), projected_fraction=energy["projected"]/energy["hidden_error"],
                                 terminal_explained=1-energy["terminal_error"]/energy["hidden_error"],
                                 branches_explained=1-energy["branch_error"]/energy["hidden_error"]))
    entry = costs["wiki_test"]["paid_four_pass_floor"]["native6"]
    floor = entry["four_pass_floor_GB"]
    native6 = costs["wiki_test"]["levels"]["common_native6"]["fits"]["native"]["mean_GB"]
    core = (native6 - floor) / 2
    hidden = 5280
    adapter = (2 * hidden) * hidden * 2
    total_gb = floor + core + adapter / 1e9
    return dict(revision=raw[0]["revision"],wiki_revision=raw[0]["wiki_revision"],corpora=corpora,
                seconds=raw[-1]["seconds"],bytes=dict(four_pass_GB=floor, core_GB=core, adapter_B=adapter,
                    modeled_GB=total_gb, native_six_GB=native6, ratio_ceiling=native6/total_gb,
                    remaining_B_for_1_15=1e9 * (native6/1.15-total_gb),
                    secant_window_B_if_all_BF16=16*4*4*hidden*2),
                sha256={p.name:digest(p) for p in (raw_file,reference,protocol,cost_file)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "reference", "protocol", "cost"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.raw, args.reference, args.protocol, args.cost), indent=2, allow_nan=False))
