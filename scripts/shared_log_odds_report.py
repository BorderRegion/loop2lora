"""Verify paired optima by independent matrix scaling and price the actual lookup policy."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from logit_direction import digest,read
from matched_response_cost import optimize,qmean,quality
from observed_successors_report import interval


def verify_witness(bits,observed):
    raw=(bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    exp=np.exp(raw-raw.max(-1,keepdims=True))
    prob=exp/exp.sum(-1,keepdims=True)
    p=prob[:,1]
    m=p.sum(0)
    r=prob[:,0].copy()
    updates=0
    for updates in range(3000):
        r*=m/r.sum(0)
        r/=r.sum(1,keepdims=True)
        err=np.sum(np.abs(r.sum(0)-m))
        if err<2e-13:
            break
    kl=np.sum(p*np.log(p/r),axis=1)
    gap=float(np.abs(kl-observed["opt"]).max())
    if max(gap,err)>2e-9:
        raise ValueError(f"independent proportional fitting mismatch {gap}, {err}")
    return dict(iterations=updates+1,column_l1=float(err),max_kl_difference=gap)


def report(raw,manifest,weights,witness,ref,archive,prior,protocol):
    data,base,prev=read(raw),read(ref),read(archive)
    meta=json.loads(manifest.read_text())
    former=json.loads(prior.read_text())
    if (data[-1].get("positions")!=2048 or data[0]["manifest_sha256"]!=digest(manifest)
            or data[0]["weights_sha256"]!=digest(weights) or data[-1]["witness_sha256"]!=digest(witness)
            or data[0]["protocol_sha256"]!=digest(protocol) or meta["archive_sha256"]!=digest(archive)
            or meta["reference_sha256"]!=digest(ref) or former["inputs_sha256"][ref.name]!=digest(ref)):
        raise ValueError("reference or artifacts differ")
    menu=("native4","native5","native6","native7","native8","raw4","zero4","plain_diag","plain_rank",
          "late5","late5_diag","late5_rank","table_raw","lex_diag","lex_rank","sham_diag","sham_rank")
    deploy=("full","half","sham_full","sham_half")
    rows={(r["corpus"],r["i"],r["arm"]):r for r in data if r["kind"]=="arm"}
    coarse={(r["corpus"],r["i"],r["arm"]):r for r in base if r["kind"]=="arm"}
    saved={(r["corpus"],r["i"],r["arm"]):r for r in prev if r["kind"]=="arm"}
    docs={(r["corpus"],r["i"]):r for r in data if r["kind"]=="document"}
    positions={r["offset"]+j:(r["corpus"],r["i"],w) for r in meta["documents"] for j,w in enumerate(r["inputs"][:-1])}
    if len(positions)!=3584 or len(docs)!=16 or len(rows)!=64:
        raise ValueError("missing canonical source or result")
    for k in docs:
        for n in menu:
            if n in ("late5","late5_diag","late5_rank","native5","native6"):
                rows[(*k,n)]=saved[(*k,{"late5":"raw0","late5_diag":"diag0","late5_rank":"rank0"}.get(n,n))]
            else:
                rows[(*k,n)]=coarse[(*k,n)]
    with np.load(weights,allow_pickle=False) as stored:
        table=stored["weights"]
        words=stored["words"].tolist()
        if (words!=[e["word"] for e in data[0]["fit"]] or table.shape!=(len(words),65536)
                or table.dtype!=np.float16 or np.any(stored["sham"]==np.arange(len(words)))):
            raise ValueError("real or shuffled deployed table differs")
        for e in data[0]["fit"]:
            samples=[positions[i] for i in e["indices"]]
            if len({d for c,d,w in samples if c=="train" and w==e["word"]})!=4:
                raise ValueError("word adjustment trained on dependent or held-out documents")
        row_bytes=table[0].nbytes
        table_bytes=table.nbytes
    names=(*menu,*deploy)
    scores={n:[] for n in names}
    corpora={}
    with np.load(witness,allow_pickle=False) as pack:
        for corpus in ("wiki_test","pg19"):
            keys=sorted(k for k in docs if k[0]==corpus)
            metrics={}
            for n in names:
                per=[quality(rows,k,n,rows[(*k,"native8")]["chosen"]) for k in keys]
                triple=[qmean(col) for col in zip(*per,strict=True)]
                scores[n].extend(triple)
                metrics[n]=dict(kl=float(triple[0]),nll=float(triple[1]),teacher_matches=int(1024*(1-triple[2])))
            hit=sum(len(docs[k]["covered"]) for k in keys)
            on_hit={}
            paired={}
            for n in ("raw4",*deploy):
                on_hit[n]=mean(rows[(*k,n)]["kl"][i] for k in keys for i in docs[k]["covered"])
                diff=[mean(rows[(*k,n)]["kl"])-mean(rows[(*k,"raw4")]["kl"]) for k in keys]
                paired[n]=dict(delta=mean(diff),document_interval=interval(diff))
            diagnostics={}
            checked=[]
            for kind in ("matched","shuffled"):
                pairs=[r for r in data if r["kind"]=="pair" and r["corpus"]==corpus and r["rule"]==kind]
                idx=[i for r in pairs for i in r["indices"]]
                if not pairs or len(set(idx))!=len(idx):
                    raise ValueError("a held-out context is absent or reused in this pairing")
                if checked and set(idx)!=set(checked):
                    raise ValueError("shuffled control changed the set of contexts")
                checked=idx
                for r in pairs:
                    expected=[(corpus,d,w) for d,w in zip(r["docs"],r["words"])]
                    if [positions[i] for i in r["indices"]]!=expected:
                        raise ValueError("pair identities do not match manifest")
                same_word=sum(r["words"][0]==r["words"][1] for r in pairs)
                same_doc=sum(r["docs"][0]==r["docs"][1] for r in pairs)
                if kind=="matched" and (same_word!=len(pairs) or same_doc):
                    raise ValueError("same-word pair is not cross-document")
                base_kl=mean(v for r in pairs for v in r["base"])
                best=mean(v for r in pairs for v in r["opt"])
                diagnostics[kind]=dict(pairs=len(pairs),positions=len(idx),same_word=same_word,same_document=same_doc,
                    base=base_kl,optimal=best,removed_fraction=1-best/base_kl,
                    panel_lower_bound_with_free_singletons=best*len(idx)/1024,max_row_error=max(r["marginal_error"] for r in pairs))
                if kind=="matched":
                    diagnostics[kind]["independent_witness"]=verify_witness(pack[corpus],pairs[0])
            corpora[corpus]=dict(scores=metrics,matched=diagnostics,covered_positions=hit,covered_kl=on_hit,paired=paired,
                                fp64_baseline_error=max(docs[k]["base_max_fp64_difference"] for k in keys))
    all_hits=sum(v["covered_positions"] for v in corpora.values())
    prices=former["matrix_bytes"].copy()
    cost=prices["raw4"]+row_bytes*all_hits/2048
    bounds={}
    for n in deploy:
        result=optimize(scores,prices,menu,n)
        bounds[n]=dict(**result,ratio=result["mean_GB"]*1e9/cost)
    return dict(revision=meta["revision"],wiki_revision=meta["wiki_revision"],gpu_collection_seconds=meta["seconds"],
                cpu_seconds=data[-1]["seconds"],table_bytes=table_bytes,row_bytes=row_bytes,average_bytes=cost,corpora=corpora,
                matched=bounds,archive_sha256=digest(archive),reference_sha256=digest(ref),prior_sha256=digest(prior),
                inputs_sha256={p.name:digest(p) for p in (raw,manifest,weights,witness,protocol)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","manifest","weights","witness","ref","archive","prior","protocol"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
