"""Archive reproducible shallow and teacher logit bit patterns in temporary CPU storage."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from causal_control import REV,TRAIN_HASH
from delayed_secants import attention_history
from depth_bank_readouts import scores
from huginn_runtime import article_panel,load_model,step,sync
from logit_direction import digest,read
from middle_entry import expand,initialize
from midpoint_response import token_digest
from return_head import coda


@torch.inference_mode()
def run(args):
    start=perf_counter()
    ref,orig=read(args.reference),read(args.archive)
    if (ref[0]["reference_sha256"]!=digest(args.archive) or digest(args.train)!=TRAIN_HASH
            or ref[0]["revision"]!=REV or ref[0]["test_sha256"]!=digest(args.assets/"test.parquet")
            or ref[0]["pg19_sha256"]!=digest(args.books)):
        raise ValueError("data or checkpoint mismatch")
    model,tok=load_model(args.assets/"huginn","musa")
    train=article_panel(args.train,tok,96,16,62020)
    if [m for m,_ in train]!=orig[0]["train_documents"]:
        raise ValueError("wrong calibration documents")
    held=[r for r in orig if r["kind"]=="document"]
    baseline={(r["corpus"],r["i"]):r for r in ref if r.get("arm")=="raw4"}
    docs=[("train",i,206200+i,cpu,m) for i,(m,cpu) in enumerate(train)]
    docs += [(r["corpus"],r["i"],r["seed"],torch.tensor(r["inputs"]),r["meta"]) for r in held]
    total=sum(len(cpu)-1 for _,_,_,cpu,_ in docs)
    vocab=model.transformer.wte.weight.shape[0]
    if total!=3584 or args.scratch.exists() or args.output.exists():
        raise ValueError("archive path occupied or missing input")
    packed=np.lib.format.open_memmap(args.scratch,mode="w+",dtype="<u2",shape=(total,2,vocab))
    documents=[]
    offset=0
    for corpus,i,seed,cpu,meta in docs:
        e,h0,freq=initialize(model,cpu,seed,"musa")
        h=h0
        banks={}
        for d in range(1,9):
            with attention_history() as kv:
                h=step(model,h,e,freq,d)
            banks[d]=kv
            if d==7:
                with attention_history() as final:
                    coda(model,h,freq)
        teacher=coda(model,h,freq)[0]
        h=h0.expand(4,-1,-1).contiguous()
        emb=e.expand_as(h).contiguous()
        for d in range(4,8):
            with attention_history(expand(banks[d],4)):
                h=step(model,h,emb,freq,d)
        with attention_history(expand(final,4)):
            shallow=coda(model,h,freq)[0]
        if corpus!="train":
            obs=scores(shallow,teacher.log_softmax(-1),cpu[1:].to("musa"))
            if any(obs[f]!=baseline[(corpus,i)][f] for f in obs):
                raise ValueError("held-out shallow distribution differs from E156")
        length=len(cpu)-1
        for lane,value in enumerate((shallow,teacher)):
            b=value.bfloat16()
            if not torch.equal(b.float(),value):
                raise ValueError("logits cannot be preserved in BF16")
            packed[offset:offset+length,lane]=b.view(torch.int16).cpu().numpy().view(np.uint16)
        documents.append(dict(corpus=corpus,i=i,seed=seed,offset=offset,inputs=cpu.tolist(),meta=meta,sha256=token_digest(cpu)))
        offset+=length
    packed.flush()
    del packed
    sync("musa")
    if args.scratch.stat().st_size>=2**30:
        raise ValueError("temporary logit budget exceeded")
    out=dict(revision=REV,wiki_revision=orig[0]["wiki_revision"],test_sha256=orig[0]["test_sha256"],
             pg19_sha256=orig[0]["pg19_sha256"],train_sha256=TRAIN_HASH,archive_sha256=digest(args.archive),
             reference_sha256=digest(args.reference),protocol_sha256=digest(args.protocol),scratch_sha256=digest(args.scratch),
             rows=total,vocab=vocab,documents=documents,torch=str(torch.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name(),seconds=perf_counter()-start)
    with args.output.open("x") as f:
        json.dump(out,f,separators=(",",":"),allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","train","archive","reference","protocol","scratch","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
