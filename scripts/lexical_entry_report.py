"""Price deployable lexical readers and evaluate the paired early-input interventions."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from logit_direction import digest, read
from matched_response_cost import optimize, qmean, quality
from observed_successors_report import interval
from source_additivity import min_cost


def report(raw,weights,archive,prior,protocol):
    data,ref = read(raw),read(archive)
    previous = json.loads(prior.read_text())
    if (data[-1].get("positions")!=2048 or data[0]["reference_sha256"]!=digest(archive)
            or data[0]["protocol_sha256"]!=digest(protocol) or data[2]["weights_sha256"]!=digest(weights)
            or previous["inputs_sha256"][archive.name]!=digest(archive) or data[0]["revision"]!=ref[0]["revision"]):
        raise ValueError("evidence sources differ")
    docs = {(r["corpus"],r["i"]):r for r in data if r["kind"]=="document"}
    reference_docs = {(r["corpus"],r["i"]):r for r in ref if r["kind"]=="document"}
    rows = {(r["corpus"],r["i"],r["arm"]):r for r in data if r["kind"]=="arm"}
    saved = {(r["corpus"],r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    names = set(n for c,i,n in rows)
    if (len(docs)!=16 or set(docs)!=set(reference_docs) or len(rows)!=16*16
            or any(not all((*key,n) in rows for n in names) for key in docs)):
        raise ValueError("incomplete factorial intervention")
    late = {"late5":"raw0","late5_diag":"diag0","late5_rank":"rank0"}
    for k,doc in docs.items():
        expected = reference_docs[k]
        if (doc["token_sha256"],doc["seed"])!=(expected["token_sha256"],expected["seed"]):
            raise ValueError("reference alignment")
        for name in ("native7","native8"):
            if any(rows[(*k,name)][f]!=saved[(*k,name)][f] for f in ("kl","nll","chosen")):
                raise ValueError("native logits did not reproduce archived per-position scores")
        for new,old in {**late,"native5":"native5","native6":"native6"}.items():
            rows[(*k,new)] = saved[(*k,old)]
    native = ("native4","native5","native6","native7","native8")
    menu = (*native,"raw4","zero4","plain_diag","plain_rank",*late)
    actions = ("table_raw","lex_diag","lex_rank","sham_diag","sham_rank")
    options = ("raw4","zero4","plain_diag","plain_rank","table_raw","lex_diag","lex_rank","sham_diag","sham_rank")
    for k in docs:
        idx = np.argmin([rows[(*k,n)]["kl"] for n in options],axis=0)
        at = np.arange(len(idx))
        rows[(*k,"word_oracle")] = {f:np.asarray([rows[(*k,n)][f] for n in options])[idx,at].tolist()
                                    for f in ("kl","nll","chosen")}
    hbytes = previous["matrix_bytes"]
    c4 = 2*hbytes["native5"]-hbytes["native6"]
    price = {n:hbytes[n] for n in native if n!="native4"}
    price.update({n:hbytes[a] for n,a in late.items()})
    price.update({n:c4 for n in ("native4","raw4","zero4","word_oracle")})
    row_bytes = data[1]["row_bytes"]
    price["table_raw"] = c4+row_bytes
    with np.load(weights,allow_pickle=False) as w:
        for name in ("lex","sham","plain"):
            full = sum(w[k].nbytes for k in w.files if k.startswith(name+"_"))
            diag = sum(w[name+"_"+k].nbytes for k in ("gain","bias","mean","scale"))
            record = data[2]["diagnostics"][name]
            if (full,diag)!=(record["bytes"],record["diagonal_bytes"]):
                raise ValueError("stored coefficients or deployment prices differ")
            fetch = 0 if name=="plain" else row_bytes
            price[name+"_rank"] = c4+full+fetch
            price[name+"_diag"] = c4+diag+fetch
    all_names = sorted({n for c,i,n in rows})
    all_quality = {n:[] for n in all_names}
    domains = {}
    for corpus in ("wiki_test","pg19"):
        keys = sorted(k for k in docs if k[0]==corpus)
        if len(keys)!=8:
            raise ValueError("wrong corpus partition")
        scores = {}
        for n in all_names:
            per_document = [quality(rows,k,n,rows[(*k,"native8")]["chosen"]) for k in keys]
            triple = [qmean(column) for column in zip(*per_document,strict=True)]
            all_quality[n].extend(triple)
            scores[n] = dict(kl=float(triple[0]),nll=float(triple[1]),teacher_matches=int(1024*(1-triple[2])))
        best = min(("raw4","zero4","plain_diag","plain_rank"),key=lambda n:scores[n]["kl"])
        contrasts = [(n,best) for n in actions]+[("lex_rank","sham_rank"),("lex_diag","sham_diag"),
                     ("table_raw","ctx_self"),("lex_history","ctx_history"),("table_raw","lex_history"),
                     ("ctx_self","ctx_history"),("ctx_history","true3")]
        diffs = {}
        for a,b in contrasts:
            delta = [mean(rows[(*k,a)]["kl"])-mean(rows[(*k,b)]["kl"]) for k in keys]
            diffs[a+"-"+b] = dict(delta=mean(delta),paired_document_interval=interval(delta))
        front = []
        for c in sorted({price[n] for n in menu}):
            y = min(scores[n]["kl"] for n in menu if price[n]==c)
            if not front or y<front[-1][1]:
                front.append((c/1e9,y))
        domains[corpus] = dict(scores=scores,paired_kl=diffs,best_direct=best,
            oracle_kl_ratio=max(0.,min_cost(scores["word_oracle"]["kl"],front)/(c4/1e9)),
            unseen_train_positions=sum(docs[k]["unseen_train_positions"] for k in keys),
            attention_check=max(a["delta"] for k in keys for a in docs[k]["audits"]))
    bounds = {}
    for n in (*actions,"word_oracle"):
        lp = optimize(all_quality,price,menu,n)
        bounds[n] = dict(**lp,matched_matrix_ratio=1e9*lp["mean_GB"]/price[n])
    return dict(revision=data[0]["revision"],wiki_revision=data[0]["wiki_revision"],
                inputs_sha256={p.name:digest(p) for p in (raw,weights,prior,protocol)},reference_sha256=digest(archive),
                seconds=data[-1]["seconds"],fit=data[2]["diagnostics"],table={k:v for k,v in data[1].items() if k!="keys"},
                table_materialized_rows=len(data[1]["keys"]),matrix_bytes=price,corpora=domains,matched=bounds,
                word_oracle_actions=options)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","weights","archive","prior","protocol"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
