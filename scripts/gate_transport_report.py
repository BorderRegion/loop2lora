"""Compare paid FFN responses against recomputation and the previously measured delayed-history baselines."""

import argparse
import json
from pathlib import Path
from statistics import mean

from logit_direction import digest, read
from observed_successors_report import interval

NATIVE = ("native4", "native5", "native6", "native8")
METHODS = NATIVE + ("fresh_replay", "fifth_replay", "dense4", "dense_bf", "linear128", "gates128", "input128",
                    "output128", "full_ffn", "dense4_fifth", "gates128_fifth")


def report(rawfile, ref, capturefile, fitfile, protocol, price):
    raw, old = read(rawfile), read(ref)
    fit = json.loads(fitfile.read_text())
    calibration = json.loads(capturefile.read_text())
    original = json.loads(price.read_text())
    setup = raw[0]
    if (raw[-1]["kind"] != "complete" or raw[-1]["positions"] != 3584 or setup["reference_sha256"] != digest(ref)
            or setup["fit_sha256"] != digest(fitfile) or fit["capture_sha256"] != digest(capturefile)
            or setup["capture_sha256"] != digest(capturefile) or setup["protocol_sha256"] != digest(protocol)
            or fit["protocol_sha256"] != setup["protocol_sha256"] or calibration["reference_sha256"] != digest(ref)
            or original["sha256"][ref.name] != digest(ref)):
        raise ValueError("source, price or completion differs")
    docs = {(x["corpus"], x["i"]): x for x in raw if x["kind"] == "document"}
    source_docs = {(x["corpus"], x["i"]): x for x in old if x["kind"] == "document"}
    checks = {(x["corpus"], x["i"]): x for x in raw if x["kind"] == "audit"}
    measured = {(x["corpus"], x["i"], x["arm"]): x for x in raw if x["kind"] == "arm"}
    prev = {(x["corpus"], x["i"], x["arm"]): x for x in old if x["kind"] == "arm"}
    if (len(docs)!=24 or set(docs)!=set(checks) or set(docs)!=set(source_docs) or
            len(raw)!=2+len(docs)*(2+len(METHODS)) or len(measured)!=len(docs)*len(METHODS)):
        raise ValueError("incomplete series")
    for key, doc in docs.items():
        if any(doc[field] != source_docs[key][field] for field in ("labels", "token_sha256", "seed")):
            raise ValueError("test prefixes differ")
        for name in METHODS:
            arm = measured[(*key, name)]
            if any(len(arm[f]) != len(doc["labels"]) for f in ("kl","kl6","nll","margin","chosen")):
                raise ValueError("missing value in a sequence")
            if min(min(arm["kl"]), min(arm["kl6"])) < -1e-5:
                raise ValueError("invalid KL")
            if name in (*NATIVE, "fresh_replay", "fifth_replay"):
                other = prev[(*key, name)]
                for field in ("chosen", "margin", "kl", "kl6", "nll"):
                    if max(abs(a-b) for a,b in zip(arm[field],other[field],strict=True)) > 1e-5:
                        raise ValueError("independent run differs")
    corpora = {}
    for corpus in ("wiki_test","pg19"):
        keys = sorted(k for k in docs if k[0]==corpus)
        def records(name):
            table = measured if name in METHODS else prev
            return [table[(*k,name)] for k in keys]
        def flatten(name, field):
            return [v for r in records(name) for v in r[field]]
        teacher = flatten("native8","chosen")
        text = [v for k in keys for v in docs[k]["labels"]]
        base = flatten("native5","chosen")
        strongest = original["corpora"][corpus]["strongest_observed_control"]
        arms = tuple(dict.fromkeys((*METHODS, "sub_layers", strongest, "priv_ffn")))
        stats = {}
        for name in arms:
            choices = flatten(name,"chosen")
            stats[name] = dict(kl=mean(flatten(name,"kl")),kl6=mean(flatten(name,"kl6")),nll=mean(flatten(name,"nll")),
                               matches=sum(a==b for a,b in zip(choices,teacher)),text_matches=sum(a==b for a,b in zip(choices,text)),
                               fixed_vs_fifth=sum(a==t and b!=t for a,b,t in zip(choices,base,teacher)),
                               lost_vs_fifth=sum(a!=t and b==t for a,b,t in zip(choices,base,teacher)))
        pairs = {}
        for name, other in (("gates128",strongest),("dense4",strongest),("gates128","dense4"),("gates128","linear128"),
                            ("dense4","dense_bf"),("dense4","full_ffn"),("gates128","full_ffn"),("full_ffn","native6"),
                            ("gates128","gates128_fifth"),("dense4","dense4_fifth"),
                            ("gates128","sub_layers"),("dense4","sub_layers"),("input128","full_ffn"),("output128","full_ffn")):
            ds = [mean(r["kl"])-mean(s["kl"]) for r,s in zip(records(name),records(other),strict=True)]
            pairs[f"{name} minus {other}"] = dict(value=mean(ds),paired_95=interval(ds))
        gates = {}
        six = stats["native6"]
        n = len(teacher)
        for name in ("dense4","linear128","gates128","full_ffn"):
            s = stats[name]
            gates[name] = (s["kl"]<=stats[strongest]["kl"]-.025 and s["kl"]<=six["kl"]+.015
                           and s["nll"]<=six["nll"]+.05 and s["matches"]>=six["matches"]-n*.01)
        errors=[e for k in keys for e in checks[k]["gate_relative_errors"] or []]
        corpora[corpus] = dict(n=n,methods=stats,strongest_control=strongest,gate=gates,paired_kl=pairs,
                               independent_projection_max_relative_error=max(errors),projection_checks=len(errors))
    b = original["bytes"]
    costs = {}
    for name, added in setup["bytes"].items():
        gb = b["modeled_GB"]+added/1e9
        costs[name] = dict(added_matrix_bytes=added,logical_GB=gb,native6_byte_ratio=b["native_six_GB"]/gb)
    return dict(revision=setup["revision"],wiki_revision=setup["wiki_revision"],corpora=corpora,matrix_cost=costs,
                seconds=dict(capture=calibration["seconds"],cpu_fit=fit["seconds"],eval=raw[-1]["seconds"]),
                sha256={p.name:digest(p) for p in (rawfile,ref,capturefile,fitfile,protocol,price)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","ref","calibration","fit","protocol","price"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.raw,args.ref,args.calibration,args.fit,args.protocol,args.price),indent=2,allow_nan=False))
