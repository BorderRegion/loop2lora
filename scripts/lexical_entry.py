"""Separate deterministic lexical computation from contextual reads before entering four late passes."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from causal_control import REV, TRAIN_HASH
from delayed_secants import attention_history
from depth_bank_readouts import scores
from huginn_runtime import article_panel, load_model, step, sync
from logit_direction import digest, read
from middle_entry import expand, fit, initialize, predict_inputs
from midpoint_response import token_digest
from return_head import coda


FEATURES = {"plain":("initial","prelude"), "lex":("initial","prelude","lex"),
            "sham":("initial","prelude","sham")}


def self_attention(q,k,v,*args,**kwargs):
    if q.shape!=k.shape or k.shape!=v.shape:
        raise ValueError("singleton attention needs one value for every query head")
    return v.contiguous()


def isolated_batch(model,ids):
    # Each batch item is a real sequence of length one, always at position zero.
    e,_ = model.embed_inputs(ids[:,None])
    h = torch.zeros_like(e)
    for d in range(1,4):
        h = step(model,h,e,model.freqs_cis[:,:1],d)
    return e[:,0],h[:,0]


def table_rows(model,inputs,device):
    vocab = model.transformer.wte.weight.shape[0]
    perm = np.random.default_rng(156070).permutation(vocab)
    ids = np.unique(np.concatenate([x[:-1].numpy() for x in inputs]))
    keys = np.union1d(ids,perm[ids])
    blocks = [isolated_batch(model,torch.from_numpy(chunk).to(device)) for chunk in np.array_split(keys,(len(keys)+63)//64)]
    embeddings,states = [torch.cat(parts).contiguous() for parts in zip(*blocks,strict=True)]
    index = torch.full((vocab,),-1,dtype=torch.long,device=device)
    index[torch.from_numpy(keys).to(device)] = torch.arange(len(keys),device=device)
    shuffled_index = index[torch.from_numpy(perm).to(device)]
    audits = []
    for i in (0,len(keys)//2,len(keys)-1):
        e,h = isolated_batch(model,torch.tensor([int(keys[i])],device=device))
        for name,answer,observed in (("prelude",e,embeddings[i]),("third",h,states[i])):
            err = float((answer.float()-observed.float()).norm()/answer.float().norm())
            if not np.isfinite(err) or err>.04:
                raise ValueError(f"independent single-token reference differs by {err}")
            audits.append(dict(id=int(keys[i]),stage=name,relative=err))
    state_hash = hashlib.sha256(states.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    row_bytes = states.shape[1]*states.element_size()
    meta = dict(vocab=vocab,width=states.shape[1],row_bytes=row_bytes,full_table_bytes=vocab*row_bytes,
                keys=keys.tolist(),row_sha256=state_hash,singleton_checks=audits,perm_seed=156070)
    def lookup(cpu):
        word = cpu[:-1].to(device)
        addr,sham = index[word],shuffled_index[word]
        if addr.min()<0 or sham.min()<0:
            raise ValueError("requested an unmaterialized lexical address")
        return embeddings[addr][None],states[addr][None],states[sham][None]
    return lookup,meta


@torch.inference_mode()
def run(args):
    start = perf_counter()
    archive = read(args.reference)
    setup = archive[0]
    if (setup["revision"]!=REV or setup["train_sha256"]!=TRAIN_HASH or digest(args.train)!=TRAIN_HASH
            or setup["test_sha256"]!=digest(args.assets/"test.parquet") or setup["pg19_sha256"]!=digest(args.books)
            or archive[-1].get("positions")!=2048):
        raise ValueError("reference, weights or corpus differ")
    model,tok = load_model(args.assets/"huginn",args.device)
    if model.config.test_time_noise or len(model.transformer.core_block)!=4:
        raise ValueError("requires a deterministic four-block core")
    train = article_panel(args.train,tok,96,16,62020)
    docs = [r for r in archive if r["kind"]=="document"]
    held = [(r,torch.tensor(r["inputs"])) for r in docs]
    if ([m for m,_ in train]!=setup["train_documents"] or len(held)!=16
            or any(token_digest(cpu)!=r["token_sha256"] for r,cpu in held)
            or {m["article"] for m,_ in train}.intersection(r["meta"].get("article") for r in docs)):
        raise ValueError("training or reference positions differ")
    vocab_train = set(torch.cat([cpu[:-1] for _,cpu in train]).tolist())
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=setup["wiki_revision"],train_sha256=TRAIN_HASH,
             test_sha256=setup["test_sha256"],pg19_sha256=setup["pg19_sha256"],reference_sha256=digest(args.reference),
             train_documents=setup["train_documents"],protocol_sha256=digest(args.protocol),torch=str(torch.__version__),
             transformers=transformers.__version__,device=torch.musa.get_device_name())
        began = perf_counter()
        lookup,meta = table_rows(model,[cpu for _,cpu in train+held],args.device)
        emit(kind="table",build_seconds=perf_counter()-began,**meta)
        rows = []
        for i,(_,cpu) in enumerate(train):
            e,h0,freq = initialize(model,cpu,206200+i,args.device)
            h = h0
            for d in range(1,4):
                h = step(model,h,e,freq,d)
            _,lex,sham = lookup(cpu)
            examples = dict(initial=h0,prelude=e,third=h,lex=lex,sham=sham)
            rows.append({k:t[0].float().cpu().numpy() for k,t in examples.items()})
        maps = [(name,"initial","third",features,156110) for name,features in FEATURES.items()]
        arrays,diagnostics = fit(rows,maps)
        del rows
        with args.weights.open("xb") as f:
            np.savez_compressed(f,**arrays)
        with np.load(args.weights,allow_pickle=False) as pack:
            weights = {k:torch.from_numpy(pack[k]).float().to(args.device) for k in pack.files}
        emit(kind="fit",positions=1536,diagnostics=diagnostics,weights_sha256=digest(args.weights))
        for doc,cpu in held:
            corpus,i = doc["corpus"],doc["i"]
            e,h0,freq = initialize(model,cpu,doc["seed"],args.device)
            lexical_e,lex,sham = lookup(cpu)
            states,banks = {0:h0},{}
            for d in range(1,9):
                with attention_history() as kv:
                    states[d] = step(model,states[d-1],e,freq,d)
                banks[d] = kv
            with attention_history() as final_kv:
                native = coda(model,states[7],freq)[0]
            teacher_logits = coda(model,states[8],freq)[0]
            teacher = teacher_logits.log_softmax(-1)
            labels = cpu[1:].to(args.device)
            def record(name,logits):
                emit(kind="arm",corpus=corpus,i=i,arm=name,**scores(logits,teacher,labels))
            record("native4",coda(model,states[4],freq)[0])
            record("native7",native)
            record("native8",teacher_logits)
            zero = torch.zeros_like(h0)
            sources = dict(initial=h0,prelude=e,lex=lex,sham=sham)
            entries = dict(raw4=h0,zero4=zero,table_raw=lex,true3=states[3])
            for name,features in FEATURES.items():
                entries[name+"_diag"],entries[name+"_rank"] = predict_inputs(weights,name,h0,[sources[k] for k in features])
            hself = zero
            with patch.object(F,"scaled_dot_product_attention",self_attention):
                for d in range(1,4):
                    hself = step(model,hself,e,freq,d)
            entries["ctx_self"] = hself
            eh = torch.cat((lexical_e,e))
            h = torch.cat((zero,zero))
            for d in range(1,4):
                with attention_history(expand(banks[d],2)):
                    h = step(model,h,eh,freq,d)
            entries["lex_history"],entries["ctx_history"] = h.tensor_split(2)
            audits = [] if i==0 else None
            groups = (("raw4","plain_diag","plain_rank","true3"),("table_raw","lex_diag","lex_rank","sham_rank"),
                      ("zero4","ctx_self","lex_history","ctx_history"),("sham_diag",))
            for group in groups:
                h = torch.cat([entries[name] for name in group])
                for d in range(4,8):
                    with attention_history(expand(banks[d],len(group)),audits if group[0]=="raw4" else None):
                        h = step(model,h,e.expand_as(h).contiguous(),freq,d)
                with attention_history(expand(final_kv,len(group))):
                    logits = coda(model,h,freq)
                for name,p in zip(group,logits,strict=True):
                    if name=="true3" and not torch.equal(p,native):
                        raise ValueError("native third state failed to restore the full native vocabulary")
                    record(name,p)
            emit(kind="document",corpus=corpus,i=i,token_sha256=doc["token_sha256"],seed=doc["seed"],
                 unseen_train_positions=sum(id not in vocab_train for id in cpu[:-1].tolist()),audits=audits or [])
        sync(args.device)
        if out.tell()>3*2**20 or args.weights.stat().st_size>5*2**20:
            raise ValueError("archive exceeds predeclared budget")
        emit(kind="complete",positions=2048,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","train","reference","protocol","weights","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
