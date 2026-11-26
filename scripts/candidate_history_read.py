"""Attach candidate-specific past successor statistics to a single shallow Huginn readout."""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from candidate_margins import documents
from causal_control import REV
from gate_curvature import ordered_candidates
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from return_head import coda


K = 32
TRAIN = 96


def read_heads(model, state, freq):
    original = F.scaled_dot_product_attention
    visits = []
    def observe(q, k, v, *args, **kwargs):
        output = original(q, k, v, *args, **kwargs)
        if len(visits) + 1 == len(model.transformer.coda):
            dot = (q.float() @ k.float().transpose(-1, -2)) / sqrt(q.shape[-1])
            n = dot.shape[-1]
            future = torch.ones(n,n,device=q.device,dtype=torch.bool).triu(1)
            prob = dot.masked_fill(future,-torch.inf).softmax(-1)
            expected = prob @ v.float()
            if (output.float()-expected).norm() > .012 * expected.norm():
                raise ValueError("route mismatch")
            visits.append(prob)
        else:
            visits.append(None)
        return output
    with patch.object(F, "scaled_dot_product_attention", observe):
        logits = coda(model, state, freq)
    if len(visits) != len(model.transformer.coda):
        raise ValueError("unexpected number of attention layers")
    return logits, visits[-1]


def features(weights, ids, qlist, labels, vocab, audit=False):
    n, k = ids.shape
    pos = torch.arange(n, device=ids.device)
    past = pos[:,None] > pos
    routing = weights.transpose(0,1) * past[:,None]
    mass = routing.sum(-1,keepdim=True)
    if (mass[1:] <= 0).any():
        raise ValueError("strictly past mass vanished")
    routing = routing / mass.masked_fill(mass == 0,1)
    reverse_idx = (pos[:,None]-1-pos).clamp_min(0)
    reverse = routing.gather(2,reverse_idx[:,None].expand_as(routing)) * past[:,None]
    uniform = (past.float() / pos.clamp_min(1)[:,None])[:,None]
    sparse = torch.zeros((n,vocab),device=ids.device)
    sparse.scatter_(1,ids,qlist)
    actual = (labels[None,:,None] == ids[:,None,:]).float()
    previous = sparse[:, ids].permute(1,0,2)
    values = torch.cat((actual,previous),2)
    result = {}
    for name, route in (("routed",routing),("reversed",reverse),("uniform",uniform)):
        parts = (route @ values).split(k,2)
        joined = torch.cat(parts,1).transpose(1,2)
        result[name] = torch.log1p(joined/(qlist[:,:,None] + 1/vocab))
    error = 0.
    if audit:
        t = n//2
        h = min(7,weights.shape[0]-1)
        ref_w = weights[h,t,:t].cpu().double()
        ref_w /= ref_w.sum()
        for j in (0,k-1):
            token = int(ids[t,j])
            source_rows = (qlist[:t] * (ids[:t] == token)).sum(1).cpu().double()
            raw = (ref_w @ (labels[:t].cpu() == token).double(), ref_w @ source_rows)
            corrected = torch.log1p(torch.stack(raw)/(float(qlist[t,j]) + 1/vocab))
            saved = result["routed"][t,j,[h,h+weights.shape[0]]].cpu().double()
            error = max(error,float((corrected-saved).abs().max()))
        if error > 1e-4 or any(x[0].count_nonzero() for x in result.values()):
            raise ValueError("addressed history feature mismatch")
    return result, error


def check():
    rng = torch.Generator().manual_seed(141)
    n,h,v,k=11,4,17,5
    labels = torch.randint(v,(n,),generator=rng)
    q = torch.randn(n,v,generator=rng).softmax(1)
    keep,ids=q.topk(k)
    w=torch.rand(h,n,n,generator=rng)
    out,_=features(w,ids,keep,labels,v,audit=True)
    labels[6:]=(labels[6:]+1)%v
    ids[6:]=(ids[6:]+1)%v
    alt,_=features(w,ids,keep,labels,v)
    for name in out:
        torch.testing.assert_close(out[name][:6],alt[name][:6])
    print("strictly past candidate address and independent prefix sum verified")


@torch.inference_mode()
def run(args):
    start=perf_counter()
    source, panel=read(args.reference), read(args.panel)
    setup=source[0]
    manifest=json.loads(args.train_manifest.read_text())
    if (setup["revision"] != REV or setup["reference_sha256"] != digest(args.panel) or source[-1]["positions"] != 3584
            or digest(args.assets/"test.parquet") != setup["wiki_test_sha256"] or digest(args.books) != setup["pg19_panel_sha256"]):
        raise ValueError("different panel or revision")
    docs={(r["corpus"],r["i"]):r for r in panel if r["kind"]=="document"}
    if {d["article"] for d in manifest[:TRAIN]} & {r["meta"]["article"] for (c,_),r in docs.items() if c=="wiki_test"}:
        raise ValueError("training and test articles overlap")
    old={(r["corpus"],r["i"],r["arm"]):r for r in source if r["kind"]=="arm" and r["arm"].startswith("native")}
    torch.set_num_threads(6)
    model,tok=load_model(args.assets/"huginn",args.device)
    bank=torch.load(args.bank,map_location="cpu",weights_only=True)
    if bank["manifest"] != manifest or bank["rev"] != REV:
        raise ValueError("calibration bank mismatch")
    args.scratch.mkdir(exist_ok=True,parents=True)
    total, disk = 0,0
    with args.output.open("x",buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=setup["wiki_revision"],wiki_test_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"],reference_sha256=digest(args.reference),panel_sha256=digest(args.panel),
             manifest_sha256=digest(args.train_manifest),bank_sha256=digest(args.bank),torch=str(torch.__version__),
             transformers=transformers.__version__,device=torch.musa.get_device_name(),train=TRAIN,k=K)
        def save(corpus,i,row_hash,labels,shallow,deep,w):
            nonlocal total,disk
            lq,lp=shallow.log_softmax(1),deep.log_softmax(1)
            p,q=lp.exp(),lq.exp()
            ids=ordered_candidates(shallow)[1]
            lqs=lq.gather(1,ids)
            check_doc=i==0
            stats,err=features(w,ids,lqs.exp(),labels,shallow.shape[1],audit=check_doc)
            kl=(p*(lp-lq)).sum(1)
            nll=-lq.gather(1,labels[:,None])[:,0]
            y=deep.argmax(1)
            if corpus!="train":
                ref=old[corpus,i,"native4"]
                if (ref["chosen"]!=ids[:,0].tolist() or old[corpus,i,"native8"]["chosen"]!=y.tolist()
                        or max(abs(a-b) for name,values in (("kl",kl),("nll",nll)) for a,b in zip(ref[name],values.tolist()))>1e-5):
                    raise ValueError("native full-vocabulary control differs")
            tail=lq.scatter(1,ids,-torch.inf)
            outside,oid=tail.max(1)
            table=dict(ids=ids.int(),logq=lqs,teacher_prob=p.gather(1,ids),outside=outside,outside_id=oid.int(),
                       label=labels.int(),teacher=y.int(),native_kl=kl,native_nll=nll,entropy=-(q*lq).sum(1),
                       tailq=tail.logsumexp(1).exp())
            if check_doc:
                delta=stats["routed"][:,:,0]-.5
                normal=(table["tailq"]+(lqs+delta).exp().sum(1)).log()
                changed=lq.scatter(1,ids,lqs+delta).log_softmax(1)
                compact=kl+normal-(table["teacher_prob"]*delta).sum(1)
                discrepancy=float((compact-(p*(lp-changed)).sum(1)).abs().max())
                if discrepancy>1e-5:
                    raise ValueError("compressed likelihood differs from full softmax")
            else:
                discrepancy=None
            table.update({n:a.half() for n,a in stats.items()})
            path=args.scratch/f"{corpus}-{i:03d}.npz"
            with path.open("xb") as out:
                np.savez(out,**{n:v.contiguous().cpu().numpy() for n,v in table.items()})
            disk+=path.stat().st_size
            total+=len(labels)
            emit(kind="document",corpus=corpus,i=i,token_sha256=row_hash,file=path.name,file_sha256=digest(path),
                 positions=len(labels),audit_error=err,kl_identity_error=discrepancy)
            if disk>400*2**20:
                raise ValueError("feature scratch exceeds cap")
        for offset in range(0,TRAIN,4):
            group=bank["rows"][offset:offset+4]
            h4,h8=(torch.stack([r[k] for r in group]).to(args.device) for k in ("h4","h8"))
            freq=model.freqs_cis[:,:h4.shape[1]]
            shallow,w=read_heads(model,h4,freq)
            deep=coda(model,h8,freq)
            for j,r in enumerate(group):
                i=offset+j
                row_hash=hashlib.sha256(r["ids"].numpy().astype("<i8").tobytes()).hexdigest()
                if row_hash!=manifest[i]["sha256"]:
                    raise ValueError("calibration tokens differ")
                save("train",i,row_hash,r["ids"][1:].to(args.device),shallow[j],deep[j],w[j])
        del bank
        for corpus,i,meta,cpu in documents(args,tok):
            doc=docs[corpus,i]
            row_hash=hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if doc["token_sha256"]!=row_hash or doc["meta"]!=meta:
                raise ValueError("evaluation tokens differ")
            pos=torch.arange(len(cpu)-1,device=args.device)
            freq=model.freqs_cis.index_select(1,pos)
            e,_=model.embed_inputs(cpu[None,:-1].to(args.device),position_ids=pos)
            h=initial(model,e,doc["seed"])
            for d in range(1,9):
                h=step(model,h,e,freq,d)
                if d==4:
                    shallow,w=read_heads(model,h,freq)
            save(corpus,i,row_hash,cpu[1:].to(args.device),shallow[0],coda(model,h,freq)[0],w[0])
        sync(args.device)
        if total!=TRAIN*96+3584:
            raise ValueError("source cardinality differs")
        emit(kind="complete",positions=total,disk_bytes=disk,seconds=perf_counter()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("assets","books","reference","panel","bank","train_manifest","scratch","output"):
        parser.add_argument(a,type=Path,nargs="?")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--device",default="musa")
    args=parser.parse_args()
    if args.check:
        check()
    else:
        run(args)
