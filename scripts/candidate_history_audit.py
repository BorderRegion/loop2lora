"""Rebuild the entire corrected vocabulary from saved weights at the E140 sampled positions."""

import argparse
import json
from pathlib import Path

import numpy as np

from candidate_history_fit import MODES, design
from logit_direction import digest, read
from sparse_score_bound import from_bits, logprob


def audit(args):
    scores, features, raw = (read(p) for p in (args.scores,args.features,args.raw))
    original={(r["corpus"],r["i"]):r for r in raw if r["kind"]=="document"}
    files={(r["corpus"],r["i"]):r for r in features if r["kind"]=="document"}
    if raw[0]["weights_sha256"]!=digest(args.weights) or raw[0]["capture_sha256"]!=digest(args.features):
        raise ValueError("unmatched fitted model")
    results={n:dict(max_kl_error=0.,max_nll_error=0.,wrong_winner=0,positions=0) for n in (*MODES,"oracle")}
    with np.load(args.weights,allow_pickle=False) as model:
        active=model["active"]
        lookup=np.full(65536,len(active),dtype=int)
        lookup[active]=np.arange(len(active))
        for row in scores[1:-1]:
            key=row["corpus"],row["i"]
            data_file=args.feature_scratch/files[key]["file"]
            score_file=args.score_scratch/row["file"]
            if digest(data_file)!=files[key]["file_sha256"] or digest(score_file)!=row["file_sha256"]:
                raise ValueError("different captured tensors")
            t=row["positions"]
            with np.load(data_file,allow_pickle=False) as f:
                data={n:f[n][t].astype(float) if f[n].dtype.kind=="f" else f[n][t] for n in f.files}
            shifts={}
            for name in MODES:
                theta=model[name+"_params"]
                a=design(data,name)-model[name+"_center"]
                width=a.shape[-1]
                gains=theta[1:width+1]/model[name+"_scale"]
                shifts[name]=(a*gains).sum(-1)+theta[0]+np.r_[theta[width+1:],0.][lookup[data["ids"]]]
            with np.load(score_file,allow_pickle=False) as f:
                bits=f["bits"]
            for j,pos in enumerate(t):
                post=original[key]["arms"]
                ids=data["ids"][j]
                _,q,p=from_bits(bits[j])
                lq,lp=logprob(q),logprob(p)
                prob=np.exp(lp)
                shifts_here={n:shift[j] for n,shift in shifts.items()}
                tail=np.ones(len(q),dtype=bool)
                tail[ids]=False
                shifts_here["oracle"]=None
                for name,delta in shifts_here.items():
                    if name=="oracle":
                        out=lq+np.log(prob[tail].sum()/np.exp(lq[tail]).sum())
                        out[ids]=lp[ids]
                    else:
                        out=q.copy()
                        out[ids]+=delta
                    pred=logprob(out)
                    kl=float(prob @ (lp-pred))
                    nll=-float(pred[data["label"][j]])
                    result=results[name]
                    result["max_kl_error"]=max(result["max_kl_error"],abs(kl-post[name]["kl"][pos]))
                    result["max_nll_error"]=max(result["max_nll_error"],abs(nll-post[name]["nll"][pos]))
                    result["wrong_winner"]+=int(out.argmax()!=post[name]["chosen"][pos])
                    result["positions"]+=1
    for name,r in results.items():
        if r["positions"]!=896 or r["wrong_winner"] or max(r["max_kl_error"],r["max_nll_error"])>1e-4:
            raise ValueError(f"full-vocabulary validation failed for {name}: {r}")
    return dict(raw_sha256=digest(args.raw),score_capture_sha256=digest(args.scores),methods=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for f in ("scores","score_scratch","features","feature_scratch","weights","raw"):
        parser.add_argument(f,type=Path)
    print(json.dumps(audit(parser.parse_args()),indent=2,allow_nan=False))
