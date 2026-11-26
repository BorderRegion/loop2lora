"""Predict the value of recovering eight native sweeps from the current and previously available logits."""

import argparse
from collections import deque
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from logit_direction import digest
from shared_log_odds import log_probs


CURRENT=("negative_margin","entropy","max_probability","top_eight_mass","collision_probability","log_position")
PAST=("past_available","latest_kl","four_mean_kl","latest_realized_log_ratio","four_realized_mean",
      "latest_pair_motion","four_pair_motion","four_absolute_pair_motion","four_pair_overlap")
FRACTIONS=(.10,.25,.50,.75)


def measure(x,ids):
    history=deque(maxlen=4)
    observed=[]
    for t,(raw,word) in enumerate(zip(x,ids[:-1],strict=True)):
        ls,lp=log_probs(raw)
        s=np.exp(ls)
        first=int(ls.argmax())
        tmp=ls.copy()
        tmp[first]=-np.inf
        second=int(tmp.argmax())
        current=[float(ls[second]-ls[first]),float(-s@ls),float(s[first]),float(np.partition(s,-8)[-8:].sum()),
                 float(s@s),float(np.log1p(t))]
        if history:
            # Token ids up to the current word have been revealed.
            gains=[d[ids[t-len(history)+j+1]] for j,(_,d,_) in enumerate(history)]
            # Weight the signed change by how much of the current two-token competition that old context actually saw.
            overlap=[min(1.,(old[first]+old[second])/(s[first]+s[second])) for _,_,old in history]
            moves=[float(v*(d[first]-d[second])) for v,(_,d,_) in zip(overlap,history,strict=True)]
            ks=[k for k,_,_ in history]
            past=[1.,ks[-1],np.mean(ks),gains[-1],np.mean(gains),moves[-1],np.mean(moves),
                  np.mean(np.abs(moves)),np.mean(overlap)]
        else:
            past=[0.]*len(PAST)
        # Current teacher is used for the training target and becomes a feature only for later positions.
        diff=lp-ls
        kl=float(np.exp(lp)@diff)
        observed.append((current+past,kl))
        history.append((kl,diff,s))
    return np.asarray([a for a,_ in observed]),np.asarray([b for _,b in observed])


def ridge(x,y,count):
    a=x[:,:count]
    m=a.mean(0)
    sig=np.maximum(a.std(0),1e-6)
    z=(a-m)/sig
    center=y.mean()
    w=np.linalg.solve(z.T@z/len(z)+.1*np.eye(count),z.T@(y-center)/len(y))
    def predict(features):
        return (features[:,:count]-m)/sig@w+center
    return predict,dict(mean=m.tolist(),scale=sig.tolist(),weight=w.tolist(),target_center=float(center))


def run(args):
    start=perf_counter()
    manifest=json.loads(args.manifest.read_text())
    if digest(args.scratch)!=manifest["scratch_sha256"]:
        raise ValueError("logit bits changed")
    x=np.load(args.scratch,mmap_mode="r",allow_pickle=False)
    docs=[]
    for d in manifest["documents"]:
        ids=d["inputs"]
        features,loss=measure(x[d["offset"]:d["offset"]+len(ids)-1],ids)
        if not np.isfinite(features).all() or not np.isfinite(loss).all():
            raise ValueError("invalid input to risk model")
        docs.append((d,features,loss))
    train=np.concatenate([f for d,f,_ in docs if d["corpus"]=="train"])
    y=np.concatenate([v for d,_,v in docs if d["corpus"]=="train"])
    if train.shape!=(1536,len(CURRENT)+len(PAST)):
        raise ValueError("calibration schema mismatch")
    scorers={"margin":lambda x:x[:,0],"entropy":lambda x:x[:,1]}
    params={}
    for name,width in (("current",len(CURRENT)),("history",len(CURRENT)+len(PAST))):
        scorers[name],params[name]=ridge(train,y,width)
    thresholds={n:[float(np.quantile(sc(train),1-p)) for p in FRACTIONS] for n,sc in scorers.items()}
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup",manifest_sha256=digest(args.manifest),protocol_sha256=digest(args.protocol),revision=manifest["revision"],
             wiki_revision=manifest["wiki_revision"],current=CURRENT,past=PAST,fractions=FRACTIONS,thresholds=thresholds,
             parameters=params,training_rows=len(y))
        for d,f,y in docs:
            if d["corpus"]!="train":
                emit(kind="scores",corpus=d["corpus"],i=d["i"],sha256=d["sha256"],kl_original=y.tolist(),
                     scores={n:sc(f).tolist() for n,sc in scorers.items()})
        emit(kind="complete",positions=2048,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("scratch","manifest","protocol","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
