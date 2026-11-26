"""Compare fitted candidate-history scores against matched source-address and native-depth controls."""

import argparse
import json
from pathlib import Path
from statistics import mean

from logit_direction import digest, read
from observed_successors_report import interval


def report(args):
    raw, capture, prior = (read(path) for path in (args.raw,args.capture,args.reference))
    if (raw[-1].get("positions")!=3584 or capture[-1].get("positions")!=12800 or raw[0]["capture_sha256"]!=digest(args.capture)
            or raw[0]["weights_sha256"]!=digest(args.weights) or capture[0]["reference_sha256"]!=digest(args.reference)):
        raise ValueError("incomplete or changed inputs")
    original={(r["corpus"],r["i"],r["arm"]):r for r in prior if r["kind"]=="arm" and r["arm"].startswith("native")}
    identities={(r["corpus"],r["i"]):r["token_sha256"] for r in prior if r["kind"]=="document"}
    docs={(r["corpus"],r["i"]):r for r in raw if r["kind"]=="document"}
    if len(docs)!=len(raw)-2 or set(docs)!=set(identities):
        raise ValueError("missing or duplicate documents")
    corpora={}
    for corpus in ("wiki_test","pg19"):
        ids=sorted(i for c,i in docs if c==corpus)
        std={}
        all_rows={}
        for i in ids:
            row=docs[corpus,i]
            if row["token_sha256"]!=identities[corpus,i]:
                raise ValueError("document identity differs")
            all_rows[i]=dict(row["arms"])
            for d in (4,5,6,8):
                n=f"native{d}"
                all_rows[i][n]=original[corpus,i,n]
        for name in all_rows[ids[0]]:
            n=fixed=spoiled=matches=0
            kl,nll=[],[]
            for i in ids:
                base=all_rows[i]["native4"]["chosen"]
                teacher=all_rows[i]["native8"]["chosen"]
                arm=all_rows[i][name]
                if len(arm["kl"])!=len(teacher) or min(arm["kl"]) < -1e-5:
                    raise ValueError("bad per-position KL")
                for a,b,y in zip(arm["chosen"],base,teacher,strict=True):
                    fixed+=(a==y and b!=y)
                    spoiled+=(a!=y and b==y)
                    matches+=a==y
                kl.extend(arm["kl"])
                nll.extend(arm["nll"])
                n+=len(base)
            std[name]=dict(n=n,kl=mean(kl),nll=mean(nll),matches=matches,corrected=fixed,spoiled=spoiled)
        paired={}
        for compare in ("current","uniform","reversed","native4","native5","oracle"):
            delta=[mean(all_rows[i]["routed"]["kl"])-mean(all_rows[i][compare]["kl"]) for i in ids]
            paired["routed_minus_"+compare]=dict(mean=mean(delta),doc_interval=interval(delta))
        corpora[corpus]=dict(methods=std,paired_kl=paired,
            recovery_of_feasible_gain=(std["native4"]["kl"]-std["routed"]["kl"])/(std["native4"]["kl"]-std["oracle"]["kl"]))
    return dict(revision=capture[0]["revision"],wiki_revision=capture[0]["wiki_revision"],corpora=corpora,
                calibration_positions=raw[0]["training_positions"],calibrated_word_biases=raw[0]["active_words"],
                training_objectives=raw[0]["fits"],capture_seconds=capture[-1]["seconds"],cpu_seconds=raw[-1]["seconds"],
                scratch_bytes=capture[-1]["disk_bytes"],weights_bytes=args.weights.stat().st_size,
                memory_bytes=dict(sparse_source=32*(4+2)+4,head_weights_per_source=2*55),
                inputs_sha256={str(p):digest(p) for p in (args.raw,args.capture,args.reference,args.weights)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","capture","reference","weights"):
        parser.add_argument(name,type=Path)
    print(json.dumps(report(parser.parse_args()),indent=2,allow_nan=False))
