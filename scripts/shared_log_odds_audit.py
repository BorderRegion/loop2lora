"""Measure teacher-support overlap and solve every context's optimal bounded bias amplitude."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from logit_direction import digest,read
from shared_log_odds import log_probs
from source_additivity import min_cost


def audit(args):
    start=perf_counter()
    m=json.loads(args.manifest.read_text())
    s=json.loads(args.summary.read_text())
    price=json.loads(args.prices.read_text())["matrix_bytes"]
    data=read(args.raw)
    if (s["inputs_sha256"][args.raw.name]!=digest(args.raw) or m["scratch_sha256"]!=digest(args.scratch)
            or data[0]["weights_sha256"]!=digest(args.weights)):
        raise ValueError("source mismatch")
    x=np.load(args.scratch,mmap_mode="r",allow_pickle=False)
    with np.load(args.weights,allow_pickle=False) as f:
        table=dict(zip(f["words"].tolist(),f["weights"].astype(np.float64),strict=True))
    out={}
    for c in ("wiki_test","pg19"):
        grouping={}
        for kind in ("matched","shuffled"):
            overlap=[]
            same=0
            for r in data:
                if r["kind"]!="pair" or r["corpus"]!=c or r["rule"]!=kind:
                    continue
                p=np.exp(log_probs(x[r["indices"],1]))
                overlap.append(float(np.minimum(p[0],p[1]).sum()))
                same+=int(p[0].argmax()==p[1].argmax())
            grouping[kind]=dict(mean_overlap=mean(overlap),same_top=same,pairs=len(overlap))
        amps=[]
        for doc in m["documents"]:
            if doc["corpus"]!=c:
                continue
            for j,w in enumerate(doc["inputs"][:-1]):
                if w not in table:
                    continue
                row=doc["offset"]+j
                ls,lp=log_probs(x[row])
                b=table[w]
                target=np.exp(lp)@b
                def slope(a):
                    logits=ls+a*b
                    return np.exp(logits-logsumexp(logits))@b-target
                g0=slope(0.)
                g1=slope(1.)
                amp=0. if g0>=0 else 1. if g1<=0 else brentq(slope,0,1,xtol=1e-13)
                gain=float(amp*target-logsumexp(ls+amp*b))
                if gain < -1e-11:
                    raise ValueError("optimal amplitude worsens the baseline")
                amps.append([row,float(amp),gain])
        scores=s["corpora"][c]["scores"]
        kl=scores["raw4"]["kl"]-sum(a[2] for a in amps)/1024
        menu=[n for n in scores if n in price and n!="word_oracle"]
        front=[]
        for v in sorted({price[n] for n in menu}):
            y=min(scores[n]["kl"] for n in menu if price[n]==v)
            if not front or y<front[-1][1]:
                front.append((v/1e9,y))
        out[c]=dict(groups=grouping,oracle_kl=kl,free_amplitude_and_table_ratio=min_cost(kl,front)/(price["raw4"]/1e9),
                    optimal_zero=sum(a[1]==0 for a in amps),optimal_one=sum(a[1]==1 for a in amps),amplitudes=amps)
    return dict(revision=m["revision"],summary_sha256=digest(args.summary),protocol_sha256=digest(args.protocol),
                prices_sha256=digest(args.prices),raw_sha256=digest(args.raw),corpora=out,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("scratch","manifest","raw","weights","summary","prices","protocol","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    result=audit(args)
    with args.output.open("x") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
