"""Choose one true child to retain after the parent's native Prelude using a causal vocabulary shortlist."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers

from causal_control import REV,TRAIN_HASH
from decode import ContiguousKV,run_token,starts
from huginn_runtime import article_panel,load_model,step,sync
from logit_direction import digest,read
from middle_entry import fit,initialize,predict_inputs
from midpoint_response_fit import RIDGE
from return_head import coda


def corpus_counts(path,tok,words):
    lines=[line for line in pq.read_table(path,columns=["text"])["text"].to_pylist() if line.strip()]
    unigrams=Counter()
    successors=defaultdict(Counter)
    for start in range(0,len(lines),256):
        for elem in tok.backend_tokenizer.encode_batch(lines[start:start+256],add_special_tokens=False):
            ids=elem.ids
            unigrams.update(ids)
            for w,nxt in zip(ids,ids[1:]):
                if w in words:
                    successors[w][nxt]+=1
    def ordered(freq):
        return sorted(freq,key=lambda i:(-freq[i],i))[:16]
    return {w:ordered(c) for w,c in successors.items()},ordered(unigrams),sum(unigrams.values())


def ranking(copy,bigram,recycled):
    scores=defaultdict(float)
    for choices in ([] if copy is None else [copy],bigram,recycled):
        for rank,w in enumerate(choices,1):
            scores[w]+=1./rank
    words=sorted(scores,key=lambda w:(-scores[w],w))[:16]
    return words,[scores[w] for w in words]


def top_ids(tensor):
    scores=tensor.float().cpu().numpy()
    cutoff=np.partition(scores,-16)[-16]
    ids=np.flatnonzero(scores>=cutoff)
    return ids[np.lexsort((ids,-scores[ids]))[:16]].tolist()


def audit_coefficients(rows,stored):
    x=np.concatenate([r["prelude"] for r in rows])
    y=np.concatenate([r["goal"] for r in rows])
    n,d=x.shape
    c=x-x.mean(0,dtype=np.float64).astype(np.float32)
    c=c/np.sqrt(np.einsum("nd,nd->d",c,c)/n).clip(1e-5)
    ids=[0,319,981,1535]
    f32=c@c[ids].T/d
    z=c.astype(np.float64)
    exact=np.einsum("nd,jd->nj",z,z[ids],optimize=False)/d
    err=float(np.linalg.norm(exact-f32)/np.linalg.norm(exact))
    w={k.removeprefix("lens_"):v.astype(np.float64) for k,v in stored.items()}
    z=(x.astype(np.float64)-w["mean"][0])/w["scale"][0]
    y=y.astype(np.float64)-x-w["bias"]-z*w["gain"][0]
    cols=np.linspace(0,d-1,11,dtype=int)
    axes=[0,3,8,19,31]
    fit=np.einsum("nd,dk->nk",z,w["weights"][0][:,axes],optimize=False)
    tgt=np.einsum("nd,dk->nk",y,w["basis"][:,axes],optimize=False)
    lhs=z[:,cols].T@fit+d*RIDGE*w["weights"][0][cols][:,axes]
    rhs=z[:,cols].T@tgt
    primal=float(np.linalg.norm(lhs-rhs)/np.linalg.norm(rhs))
    if not (err<.001 and primal<.003):
        raise ValueError("independent FP64 coefficient check failed")
    return dict(gram=err,stored_primal=primal)


@torch.inference_mode()
def run(args):
    start=perf_counter()
    trace,cal=read(args.trace),read(args.calibration)
    if (trace[0]["revision"]!=REV or cal[0]["revision"]!=REV or digest(args.train)!=TRAIN_HASH
            or trace[0]["test_sha256"]!=digest(args.assets/"test.parquet") or trace[0]["pg19_sha256"]!=digest(args.books)
            or trace[-1].get("positions")!=288):
        raise ValueError("model, corpus or decoding trajectory changed")
    model,tok=load_model(args.assets/"huginn","musa")
    train=article_panel(args.train,tok,96,16,62020)
    if [m for m,_ in train]!=cal[0]["train_documents"]:
        raise ValueError("depth calibration changed")
    words={r["word"] for r in trace if r["kind"]=="position"}
    bigram,unigram,n_tokens=corpus_counts(args.train,tok,words)
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=cal[0]["wiki_revision"],trace_sha256=digest(args.trace),
             calibration_sha256=digest(args.calibration),train_sha256=TRAIN_HASH,protocol_sha256=digest(args.protocol),
             train_documents=cal[0]["train_documents"],tokenized_training_words=n_tokens,bigrams=bigram,unigrams=unigram,
             torch=str(torch.__version__),transformers=transformers.__version__,device=torch.musa.get_device_name())
        rows=[]
        for i,(_,cpu) in enumerate(train):
            e,h,freq=initialize(model,cpu,206200+i,"musa")
            for depth in range(1,9):
                h=step(model,h,e,freq,depth)
            received=[]
            def capture_head(module,inputs):
                received.append(inputs[0][0].float().cpu().numpy())
            with model.lm_head.register_forward_pre_hook(capture_head):
                coda(model,h,freq)
            if len(received)!=1:
                raise ValueError("missing frozen output-head input")
            rows.append(dict(prelude=e[0].float().cpu().numpy(),goal=received[0]))
        arrays,info=fit(rows,[("lens","prelude","goal",("prelude",),161201)])
        audit=audit_coefficients(rows,arrays)
        del rows
        with args.weights.open("xb") as f:
            np.savez_compressed(f,**arrays)
        with np.load(args.weights,allow_pickle=False) as f:
            weights={k:torch.from_numpy(f[k]).float().to("musa") for k in f.files}
        emit(kind="fit",rows=1536,weights_sha256=digest(args.weights),diagnostic=info,independent=audit)
        for doc in (r for r in trace if r["kind"]=="prompt"):
            i=doc["i"]
            reference=[r for r in trace if r["kind"]=="position" and r["i"]==i]
            prompt=doc["ids"]
            size=len(prompt)
            states=starts(model,size,48,doc["seed"])
            pos=torch.arange(size+48,device="musa")
            cache=ContiguousKV(size+48)
            original=[]
            def save_logits(module,inputs,value):
                original.append(value[0].float().cpu())
            with model.lm_head.register_forward_hook(save_logits):
                full=run_token(model,torch.tensor([prompt],device="musa"),states[0],pos[:size],cache,8)
            if int(full.argmax())!=doc["first"] or len(original)!=1 or len(original[0])!=size:
                raise ValueError("prompt logits differ")
            prompt_top=[top_ids(v) for v in original[0]]
            bank={w:ids for w,ids in zip(prompt,prompt_top,strict=True)}
            early_embeddings=[]
            def save_embed(depth,old,new,e):
                if depth==1:
                    early_embeddings.append(e)
                return new
            target_top=[]
            for j,r in enumerate(reference):
                if j>=3:
                    prior=reference[j-3]["word"]
                    bank[prior]=target_top[j-3]
                # Sources j-2 and j-1 can still belong to the unresolved predecessor block.
                w=r["word"]
                bg=bigram.get(w,unigram)
                old=bank.get(w,[])
                candidates,prior=ranking(r["copy"],bg,old)
                full=run_token(model,torch.tensor([[w]],device="musa"),states[j+1],pos[size+j:size+j+1],cache,8,save_embed)
                true=top_ids(full[0])
                if true[0]!=r["chosen"] or len(early_embeddings)!=1:
                    raise ValueError("greedy trajectory or prelude input changed")
                target_top.append(true)
                e=early_embeddings.pop()
                diag,rank=predict_inputs(weights,"lens",e,(e,))
                features=torch.stack([model.transformer.ln_f(e)[0,0],diag[0,0],rank[0,0]]).float()
                emb=model.lm_head.weight.index_select(0,torch.tensor(candidates,device="musa")).float()
                scores=features@emb.T
                audit_error=None
                if j==0:
                    double=features.cpu().double().numpy()@emb.cpu().double().numpy().T
                    audit_error=float(np.max(np.abs(double-scores.cpu().numpy())))
                    if audit_error>.001:
                        raise ValueError("shortlist selected-row scores differ from FP64 dot products")
                emit(kind="position",i=i,j=j,word=w,chosen=true[0],target_top=true,copy=r["copy"],bigram=bg,
                     recycled=old,candidates=candidates,prior=prior,scores=scores.tolist(),audit_error=audit_error)
            emit(kind="prompt",i=i,domain=doc["domain"],ids=prompt,prompt_top=prompt_top)
        sync("musa")
        if out.tell()>2*2**20 or args.weights.stat().st_size>2**20:
            raise ValueError("archive budget exceeded")
        emit(kind="complete",positions=288,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","train","trace","calibration","protocol","weights","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
