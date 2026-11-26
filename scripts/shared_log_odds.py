"""Fit shared full-vocabulary offsets by marginal matching and solve the two-context optimum."""

import argparse
from collections import Counter,defaultdict,deque
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq,linear_sum_assignment
from scipy.special import expit,logsumexp

from logit_direction import digest,read


def log_probs(bits):
    logits=(bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    return logits-logsumexp(logits,axis=-1,keepdims=True)


def pair_fit(x,y):
    """x and y have shape (two contexts, vocabulary) and are normalized log probabilities."""
    p=np.exp(y)
    mass=p.sum(0)
    delta=x[0]-x[1]
    def margin(u):
        return mass@expit(delta+u)-1
    u=brentq(margin,-float(delta.max())-2,-float(delta.min())+2,xtol=1e-13)
    log_m=np.log(mass)
    q=np.stack((log_m-np.logaddexp(0,-delta-u),log_m-np.logaddexp(0,delta+u)))
    error=float(np.max(np.abs(np.exp(q).sum(1)-1)))
    bias=log_m-np.logaddexp(x[0]+u,x[1])
    readout=x+bias
    same=np.max(np.abs(q-(readout-logsumexp(readout,axis=1,keepdims=True))))
    if max(error,same)>1e-10:
        raise ValueError("pair solution did not preserve both row and column constraints")
    return dict(eta=float(u),marginal_error=error,bias_replay_error=float(same),
                base=np.sum(p*(y-x),axis=1).tolist(),opt=np.sum(p*(y-q),axis=1).tolist())


def four_fit(x,y):
    mass=np.exp(y).sum(0)
    eta=np.zeros(len(x))
    def moments(u):
        denom=logsumexp(x+u[:,None],axis=0)
        pi=np.exp(x+u[:,None]-denom)
        joint=pi*mass
        return denom,pi,joint,joint.sum(axis=1)-1
    n_iter=0
    for n_iter in range(25):
        denom,pi,joint,err=moments(eta)
        if np.max(np.abs(err))<2e-11:
            break
        hess=np.diag(joint.sum(1))-joint@pi.T
        move=np.r_[np.linalg.solve(hess[:-1,:-1],err[:-1]),0.]
        old=np.linalg.norm(err)
        for k in range(25):
            trial=eta-move*2**(-k)
            if np.linalg.norm(moments(trial)[-1])<old:
                eta=trial
                break
        else:
            raise ValueError("no descent in marginal fit")
    denom,_,_,err=moments(eta)
    bias=np.log(mass)-denom
    bias-=bias.mean()
    deployed=bias.astype(np.float16)
    if np.max(np.abs(err))>2e-9 or not np.isfinite(deployed).all():
        raise ValueError("four-context marginal fit did not converge")
    return deployed,dict(eta=eta.tolist(),iterations=n_iter,max_row_error=float(np.max(np.abs(err))))


def pair_documents(docs):
    by_word=defaultdict(lambda:defaultdict(deque))
    for r in docs:
        for j,w in enumerate(r["inputs"][:-1]):
            by_word[w][r["i"]].append(r["offset"]+j)
    result=[]
    for w,groups in sorted(by_word.items()):
        counts=[len(v) for v in groups.values()]
        limit=min(sum(counts)//2,sum(counts)-max(counts))
        found=0
        while True:
            active=sorted((k for k in groups if groups[k]),key=lambda k:(-len(groups[k]),k))
            if len(active)<2:
                break
            a,b=active[:2]
            result.append((groups[a].popleft(),groups[b].popleft(),w,a,b))
            found+=1
        if found!=limit:
            raise ValueError("cross-document pairing missed a possible pair")
    return result


def run(args):
    start=perf_counter()
    meta=json.loads(args.manifest.read_text())
    ref=read(args.reference)
    if (meta["scratch_sha256"]!=digest(args.scratch) or meta["reference_sha256"]!=digest(args.reference)
            or meta["protocol_sha256"]!=digest(args.protocol)):
        raise ValueError("full distributions or reference changed")
    bits=np.load(args.scratch,mmap_mode="r",allow_pickle=False)
    if bits.shape!=(3584,2,65536) or bits.dtype!=np.uint16:
        raise ValueError("unexpected full-vocabulary bit layout")
    docs=meta["documents"]
    baseline={(r["corpus"],r["i"]):r for r in ref if r.get("arm")=="raw4"}
    train=[r for r in docs if r["corpus"]=="train"]
    freq=Counter()
    at=defaultdict(list)
    for d in train:
        first={}
        for i,w in enumerate(d["inputs"][:-1]):
            freq[w]+=1
            first.setdefault(w,d["offset"]+i)
        for w,i in first.items():
            at[w].append(i)
    chosen=sorted((w for w in at if len(at[w])>=4),key=lambda w:(-freq[w],w))[:24]
    mapping={w:i for i,w in enumerate(chosen)}
    rng=np.random.default_rng(158042)
    order=rng.permutation(len(chosen))
    sham=np.empty_like(order)
    sham[order]=np.roll(order,-1)
    fits=[]
    weights=[]
    for w in chosen:
        indices=at[w][:4]
        logs=log_probs(bits[indices])
        weight,info=four_fit(logs[:,0],logs[:,1])
        fits.append(dict(word=w,indices=indices,training_count=freq[w],**info))
        weights.append(weight)
    weights=np.stack(weights)
    with args.weights.open("xb") as f:
        np.savez_compressed(f,words=np.asarray(chosen),weights=weights,sham=sham)
    with np.load(args.weights,allow_pickle=False) as f:
        weights=f["weights"].astype(np.float64)
    witness={}
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=meta["revision"],wiki_revision=meta["wiki_revision"],manifest_sha256=digest(args.manifest),
             reference_sha256=digest(args.reference),protocol_sha256=digest(args.protocol),weights_sha256=digest(args.weights),
             fit=fits,sham=sham.tolist(),vocab=meta["vocab"])
        for corpus in ("wiki_test","pg19"):
            held=[r for r in docs if r["corpus"]==corpus]
            pairs=pair_documents(held)
            words=np.asarray([p[2] for p in pairs])
            da,db=(np.asarray([p[j] for p in pairs]) for j in (3,4))
            cost=1000*(words[:,None]==words[None,:])+(da[:,None]==db[None,:])
            rr,cc=linear_sum_assignment(cost)
            if np.any(rr!=np.arange(len(pairs))):
                raise ValueError("incorrect pairing indices")
            for kind,second in (("matched",rr),("shuffled",cc)):
                for j,k in enumerate(second):
                    indices=[pairs[j][0],pairs[k][1]]
                    logs=log_probs(bits[indices])
                    fit=pair_fit(logs[:,0],logs[:,1])
                    if j==0 and kind=="matched":
                        witness[corpus]=np.asarray(bits[indices])
                    emit(kind="pair",corpus=corpus,rule=kind,indices=indices,words=[int(words[j]),int(words[k])],
                         docs=[int(da[j]),int(db[k])],**fit)
            for doc in held:
                old=baseline[(corpus,doc["i"])]
                width=len(doc["inputs"])-1
                arms={n:{f:list(old[f]) for f in ("kl","nll","chosen")} for n in ("full","half","sham_full","sham_half")}
                covered=[]
                worst=0.
                for j,(w,label) in enumerate(zip(doc["inputs"][:-1],doc["inputs"][1:],strict=True)):
                    if w not in mapping:
                        continue
                    covered.append(j)
                    addr=mapping[w]
                    x,y=log_probs(bits[doc["offset"]+j])
                    p=np.exp(y)
                    source=float(p@(y-x))
                    if int(np.argmax(x))!=old["chosen"][j]:
                        raise ValueError("native shallow argmax changed")
                    worst=max(worst,abs(source-old["kl"][j]),abs(x[label]+old["nll"][j]))
                    for name,idx,gain in (("full",addr,1.),("half",addr,.5),("sham_full",sham[addr],1.),
                                          ("sham_half",sham[addr],.5)):
                        q=x+gain*weights[idx]
                        q-=logsumexp(q)
                        arms[name]["kl"][j]=float(p@(y-q))
                        arms[name]["nll"][j]=float(-q[label])
                        arms[name]["chosen"][j]=int(q.argmax())
                if worst>2e-5 or width!=128:
                    raise ValueError("archived position metric differs")
                for name,fields in arms.items():
                    emit(kind="arm",corpus=corpus,i=doc["i"],arm=name,**fields)
                emit(kind="document",corpus=corpus,i=doc["i"],covered=covered,offset=doc["offset"],sha256=doc["sha256"],
                     base_max_fp64_difference=worst)
        with args.witness.open("xb") as f:
            np.savez_compressed(f,**witness)
        if out.tell()>2*2**20 or args.weights.stat().st_size>3.1*2**20 or args.witness.stat().st_size>1.1*2**20:
            raise ValueError("archive exceeded preregistered size")
        emit(kind="complete",positions=2048,witness_sha256=digest(args.witness),seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","scratch","reference","protocol","weights","witness","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
