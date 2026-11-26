"""Match entry methods to feasible native and late-entry policies across both fresh-text domains."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from logit_direction import digest, read
from matched_response_cost import optimize, qmean, quality
from observed_successors_report import interval
from source_additivity import min_cost


def report(raw,weights,ref,pricefile,protocol):
    data = read(raw)
    previous = read(ref)
    if (data[0]["reference_sha256"]!=digest(ref) or data[0]["protocol_sha256"]!=digest(protocol)
            or data[1]["weights_sha256"]!=digest(weights) or data[-1].get("positions")!=2048):
        raise ValueError("unvalidated panel or fit")
    docs = {(r["corpus"],r["i"]):r for r in data if r["kind"]=="document"}
    past = {(r["corpus"],r["i"]):r for r in previous if r["kind"]=="document"}
    train = {r["article"] for r in data[0]["train_documents"]}
    older = {r["meta"]["article"] for (c,_),r in past.items() if c=="wiki_test"}
    if len(docs)!=16 or len(train)!=16:
        raise ValueError("wrong independent or calibration panel")
    for (corpus,i),r in docs.items():
        words = np.asarray(r["inputs"],dtype="<i8")
        if len(words)!=129 or hashlib.sha256(words.tobytes()).hexdigest()!=r["token_sha256"]:
            raise ValueError("window fingerprint mismatch")
        if corpus=="wiki_test" and r["meta"]["article"] in older|train:
            raise ValueError("earlier article in held-out panel")
        if corpus=="pg19" and (r["meta"]["panel_offset"]!=704 or r["meta"]["id"]!=past[corpus,i]["meta"]["id"]):
            raise ValueError("wrong independent book interval")
    arms = {(r["corpus"],r["i"],r["arm"]):r for r in data if r["kind"]=="arm"}
    native = ("native5","native6","native7","native8")
    entries = [f"{kind}{i}" for i in range(3) for kind in ("raw","diag","rank")]
    names = (*native,*entries,"oracle_kl")
    if len(arms)!=16*(len(native)+len(entries)):
        raise ValueError("missing inference arm")
    choices = {}
    for key in docs:
        alternatives = [arms[(*key,n)] for n in entries]
        idx = np.argmin([a["kl"] for a in alternatives],axis=0)
        where = np.arange(len(idx))
        arms[(*key,"oracle_kl")] = {f:np.asarray([a[f] for a in alternatives])[idx,where].tolist()
                                    for f in ("kl","nll","chosen")}
        choices[key] = np.bincount(idx,minlength=len(entries))
    prices = json.loads(pricefile.read_text())["native_matrix_bytes"].copy()
    prices["oracle_kl"] = prices["native5"]
    with np.load(weights,allow_pickle=False) as pack:
        for early in range(3):
            prefix = str(early)+"_"
            sizes = {k.removeprefix(prefix):pack[k].nbytes for k in pack.files if k.startswith(prefix)}
            diag = sum(sizes[k] for k in ("mean","scale","bias","gain"))
            all_weights = sum(sizes.values())
            meta = data[1]["diagnostics"][str(early)]
            if (all_weights,diag)!=(meta["bytes"],meta["diagonal_bytes"]):
                raise ValueError("weight cost differs")
            for tag,extra in (("raw",0),("diag",diag),("rank",all_weights)):
                prices[tag+str(early)] = prices["native5"]+extra
    full = {n:[] for n in names}
    domains = {}
    for corpus in ("wiki_test","pg19"):
        keys = sorted(k for k in docs if k[0]==corpus)
        scores = {}
        for n in names:
            per_doc = [quality(arms,k,n,arms[(*k,"native8")]["chosen"]) for k in keys]
            q = [qmean(x) for x in zip(*per_doc,strict=True)]
            full[n].extend(q)
            scores[n] = dict(kl=float(q[0]),nll=float(q[1]),teacher_matches=int(1024*(1-q[2])))
        diffs = {}
        late = min(("raw0","diag0","rank0"),key=lambda n:scores[n]["kl"])
        early_one = min(("raw1","diag1","rank1"),key=lambda n:scores[n]["kl"])
        for left in ("raw2","rank2","diag2"):
            for right in dict.fromkeys(("native6","raw0",late,early_one,"raw2")):
                delta = [mean(arms[(*k,left)]["kl"])-mean(arms[(*k,right)]["kl"]) for k in keys]
                diffs[left+"-"+right] = dict(mean=mean(delta),paired_document_interval=interval(delta))
        observations = [a for k in keys for a in docs[k]["attention_audits"]]
        simple = [*native,"raw0","diag0","rank0"]
        levels = sorted({prices[n] for n in simple})
        deployed = []
        for c in levels:
            y = min(scores[n]["kl"] for n in simple if prices[n]==c)
            if not deployed or y<deployed[-1][1]:
                deployed.append((c/1e9,y))
        best_route_ratio = min_cost(scores["oracle_kl"]["kl"],deployed)/(prices["native5"]/1e9)
        domains[corpus] = dict(scores=scores,best_direct_late=late,best_one_early=early_one,paired=diffs,
            hindsight_counts=dict(zip(entries,map(int,sum(choices[k] for k in keys)))),
            all_nine_kl_ratio_vs_direct=best_route_ratio,
            max_attention_change_error=max(r["delta"] for r in observations),max_attention_output_error=max(r["output"] for r in observations))
    menus = dict(native=native, native_or_raw_direct=(*native,"raw0"),native_or_direct=(*native,"raw0","diag0","rank0"),
                 with_one_early=(*native,"raw0","diag0","rank0","raw1","diag1","rank1"))
    bounds = {}
    for target in ("raw2","diag2","rank2","raw0","diag0","rank0","rank1","oracle_kl"):
        bounds[target]={}
        for name,menu in menus.items():
            res = optimize(full,prices,menu,target)
            bounds[target][name]=dict(**res,matched_matrix_ratio=res["mean_GB"]*1e9/prices[target])
    return dict(revision=data[0]["revision"],inputs_sha256={p.name:digest(p) for p in (raw,weights,ref,pricefile,protocol)},
                diagnostics=data[1]["diagnostics"],seconds=data[-1]["seconds"],matrix_bytes=prices,
                corpora=domains,matched_common=bounds)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","weights","ref","pricefile","protocol"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
