"""Measure how much of the change in the output distribution comes from earlier tokens."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

from distributed_refresh_report import native_mixture
from logit_direction import digest, read


def index(rows, kind, *fields):
    return {tuple(row[k] for k in ("corpus", "i", *fields)): row for row in rows if row["kind"] == kind}


def bootstrap(values):
    rng = Random(132)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return dict(mean=mean(values), paired_document_interval=[draws[49], draws[1949]])


def summarize(args):
    rows, previous = read(args.raw), read(args.previous)
    setup = rows[0]
    if (rows[-1]["kind"] != "complete" or previous[-1]["kind"] != "complete"
            or setup["previous_sha256"] != digest(args.previous)):
        raise ValueError("incomplete or different run")
    documents, old_docs = index(rows, "document"), index(previous, "document")
    arms, old = index(rows, "arm", "arm"), index(previous, "arm", "arm")
    geometry = index(rows, "geometry", "arm")
    bounds = json.loads(args.bound.read_text())
    costs = bounds["cost_bytes"]
    width_cost = {}
    shape = setup["matrix_bytes"]
    for width, (heads, neurons) in setup["widths"].items():
        total_heads = sum(heads)
        query_out = (shape["query"] + shape["attention_out"]) * total_heads // 55
        ffn = 4 * (shape["ffn_up"] + shape["ffn_down"]) * neurons // shape["full_ffn"]
        consumer = shape["input_injection"] + query_out + ffn
        for source in setup["sources"][width]:
            planes = 2 if source == "actual_kv" else 0 if source.startswith("anchor") else 1
            produced = total_heads if source == "self" else 220
            writer = planes * shape["query"] * produced // 55
            payload = 0 if source == "self" else planes * produced * 96 * 2
            width_cost[f"{width}_{source}"] = dict(consumer=consumer, writer=writer, total=consumer+writer,
                                                    persistent_payload_bytes_per_token_pass=payload)
    if (width_cost["wide_all"]["total"] * 2 > 3483455667 or width_cost["subsidized_actual_kv"]["consumer"] * 2 > 3483455667
            or width_cost["narrow_all"]["total"] != 1013760000):
        raise ValueError("precommitted widths have different prices")

    names = [f"native{d}" for d in (4, 5, 6, 8)]
    partial = [f"{p}{k}" for p in width_cost for k in (1, 2)]
    if set(documents) != set(old_docs) or len(arms) != len(documents) * (len(partial) + len(names)):
        raise ValueError("missing documents or arms")
    for key, doc in documents.items():
        if any(doc[f] != old_docs[key][f] for f in ("seed", "labels", "pair", "token_sha256")):
            raise ValueError("different tokens")
        for a, b in [(n,n) for n in names] + [
                (f"narrow_{m}_native{k}", f"{v}{k}") for m,v in (("all","new_v"),("anchor","anchor")) for k in (1,2)]:
            r, s = arms[key+(a,)], old[key+(b,)]
            if any(r[f] != s[f] for f in ("chosen","margin")) or any(
                    abs(u-v) > 1e-5 for f in ("kl","nll") for u,v in zip(r[f], s[f], strict=True)):
                raise ValueError(f"native mismatch {key} {a}")

    output = {}
    for corpus in sorted({key[0] for key in documents}):
        keys = sorted(key for key in documents if key[0] == corpus)
        def column(arm, metric):
            return [value for key in keys for value in arms[key+(arm,)][metric]]
        def paired(x, y):
            return bootstrap([mean(arms[key+(x,)]["kl"]) - mean(arms[key+(y,)]["kl"]) for key in keys])
        labels = [v for key in keys for v in documents[key]["labels"]]
        teacher = column("native8", "chosen")
        n = len(teacher)
        close = [v <= 0.5 for v in column("native4", "margin")]
        reference = column("native4","chosen")
        stats = {}
        for arm in names + partial:
            chosen = column(arm, "chosen")
            hit = sum(x == y for x,y in zip(chosen, teacher, strict=True))
            near_new = sum(c and i != y and j == y for c,i,j,y in zip(close,reference,chosen,teacher,strict=True))
            near_lost = sum(c and i == y and j != y for c,i,j,y in zip(close,reference,chosen,teacher,strict=True))
            stats[arm] = dict(kl=mean(column(arm, "kl")), nll=mean(column(arm,"nll")), teacher_top=hit,
                              teacher_top_rate=hit/n, text_top=sum(x==y for x,y in zip(chosen,labels,strict=True)),
                              close_corrected=near_new, close_lost=near_lost)
        numeric, effects, pricing, components = {}, {}, {}, {}
        for width in ("narrow","wide"):
            for k in (1,2):
                def name(s):
                    return f"{width}_{s}{k}"
                for s in ("anchor","all"):
                    a,b = name(s),name(s+"_native")
                    ds = sum(x!=y for x,y in zip(column(a,"chosen"), column(b,"chosen"),strict=True))/n
                    dk = stats[a]["kl"] - stats[b]["kl"]
                    if abs(dk) > .004 or ds > .04:
                        raise ValueError(f"explicit and native endpoints differ {corpus} {a} {ds} {dk}")
                    numeric[a] = dict(absolute_KL_difference=abs(dk), greedy_disagreement=ds)
                anchor = stats[name("anchor")]["kl"]
                total = anchor - stats[name("all")]["kl"]
                source_names = ("self", "past") if width == "narrow" else ("self", "past", "near", "far", "lag")
                eff = {s: dict(gain=anchor-stats[name(s)]["kl"], recovered=(anchor-stats[name(s)]["kl"])/total)
                       for s in source_names}
                eff["total_gain"] = total
                eff["past_vs_anchor"] = paired(name("anchor"),name("past"))
                if width=="wide":
                    eff["aligned_vs_lag"] = paired(name("lag"),name("past"))
                effects[f"{width}{k}"] = eff
                items = [line for key in keys for line in geometry[key+(name("all"),)]["contributions"]]
                sm,se,nm,ne,fm,fe,whole,residual,active = map(sum, zip(*items,strict=True))
                if abs((sm+nm+fm)/active-1)>1e-4 or residual/whole>1e-7:
                    raise ValueError("the causal value partition does not sum to the complete response")
                components[f"{width}{k}"] = dict(self_mass=sm/active,near_mass=nm/active,far_mass=fm/active,
                    self_energy_over_full=se/whole,near_energy_over_full=ne/whole,far_energy_over_full=fe/whole,
                    reconstruction_relative_squared_error=residual/whole)
        for p, price in width_cost.items():
            for k in (1,2):
                s = stats[f"{p}{k}"]
                mix = native_mixture(stats,s["kl"])
                native_price = costs["native4"] + (mix["mean_depth"]-4)*(costs["native5"]-costs["native4"])
                price_paid = costs["native4"] + k*price["total"]
                pricing[f"{p}{k}"] = dict(
                    native_mixture=mix, equivalent_ratio=native_price/price_paid,
                    ratio_if_writes_free=native_price/(costs["native4"]+k*price["consumer"]),
                    ratio_vs_fixed_six=costs["native6"]/price_paid, excess_KL_vs_six=s["kl"]-stats["native6"]["kl"],
                    excess_NLL_vs_six=s["nll"]-stats["native6"]["nll"], top_rate_gap_vs_six=s["teacher_top_rate"]-stats["native6"]["teacher_top_rate"])
        output[corpus] = dict(n=n,close=sum(close),stats=stats,effects=effects,numerics=numeric,
                              causal_components=components,prices=pricing)
    errors = [x for r in geometry.values() for x in r["physical_errors"]]
    if len(errors)!=352 or sum(s["n"] for s in output.values())!=rows[-1]["positions"]:
        raise ValueError(f"wrong number of prefix checks or evaluated positions: {len(errors)}")
    return dict(panels=output,price_per_step=width_cost,physical_prefix_checks=len(errors),worst_physical_error=max(errors),
                raw_seconds=rows[-1]["seconds"],inputs_sha256={str(p):digest(p) for p in (args.raw,args.previous,args.bound)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("raw","previous","bound"):
        parser.add_argument(field,type=Path)
    print(json.dumps(summarize(parser.parse_args()),indent=2,allow_nan=False))
