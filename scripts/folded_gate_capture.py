"""Capture paid recurrent SwiGLU features and their fixed signed temporal sketch."""

import argparse
import json
from math import ceil, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from candidate_margins import FourBit, documents, readout
from causal_control import REV, TRAIN_HASH
from huginn_runtime import article_panel, initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights,WEIGHTS
from midpoint_response import token_digest


WIDTH=6144


class GateFold:
    def __init__(self,width,device):
        self.width=width
        self.padded=ceil(width/WIDTH)*WIDTH
        gen=np.random.default_rng(185000)
        self.perm=torch.tensor(np.stack([gen.permutation(self.padded) for _ in range(4)]),device=device)
        self.sign=torch.tensor(gen.choice([-1,1],(4,self.padded)),device=device,dtype=torch.bfloat16)
        self.norm=sqrt(4*width/WIDTH)

    def term(self,x,t):
        padded=F.pad(x,(0,self.padded-self.width))
        signed=padded.index_select(-1,self.perm[t])*self.sign[t]
        return signed.float().reshape(len(x),-1,WIDTH).sum(1)

    def features(self,activations,held):
        early=sum(self.term(x,t) for t,x in enumerate(activations[:3]))
        late=self.term(activations[-1],3)
        result=dict(temporal=((early+late)/self.norm).bfloat16(),
                    last=(sum(self.term(activations[-1],t) for t in range(4))/self.norm).bfloat16())
        if held:
            previous=torch.cat((torch.zeros_like(early[:1]),early[:-1]))
            result["shifted"]=((previous+late)/self.norm).bfloat16()
        return result


def packed(x):
    return x.contiguous().cpu().view(torch.int16).numpy().view(np.uint16)


@torch.inference_mode()
def main(args):
    started=perf_counter()
    torch.set_num_threads(4)
    panel=read(args.panel)
    ref=read(args.previous)
    previous=np.load(args.metrics,allow_pickle=False)
    schedule=json.loads(args.schedule.read_text())
    if (panel[0]["revision"]!=REV or ref[0]["revision"]!=REV or digest(args.train)!=TRAIN_HASH
            or digest(args.metrics)!=ref[-1]["metrics_sha256"] or digest(args.books)!=panel[0]["pg19_panel_sha256"]
            or digest(args.assets/"test.parquet")!=panel[0]["wiki_test_sha256"]):
        raise ValueError("training or test references differ")
    held={(r["corpus"],r["i"]):r for r in panel if r["kind"]=="document"}
    teacher_choices={(r["corpus"],r["i"]):r["chosen"] for r in panel if r["kind"]=="arm" and r["arm"]=="bf8"}
    model,tok=load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    merged=MergedWeights(model,args.checkpoint)
    with merged.apply():
        four=FourBit(model)
    mlp=model.transformer.core_block[-1].mlp.proj
    fold=GateFold(mlp.in_features,"musa")
    train=article_panel(args.train,tok,80,96,185001)
    valid=article_panel(args.train,tok,64,12,185002,exclude_titles=[m["article"] for m,_ in train])
    cases=[(key,i,m,cpu) for key,docs in (("fit",train),("validation",valid)) for i,(m,cpu) in enumerate(docs)]
    cases+=list(documents(args,tok))
    args.scratch.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    total=0
    with (args.output/"capture.jsonl").open("x",buffering=1) as f:
        def emit(**r):
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=panel[0]["wiki_revision"],train_sha256=TRAIN_HASH,
             books_sha256=panel[0]["pg19_panel_sha256"],test_sha256=panel[0]["wiki_test_sha256"],merged_sha256=WEIGHTS,
             hashes={str(p):digest(p) for p in (args.panel,args.previous,args.metrics,args.schedule,args.protocol,Path(__file__))},
             torch=str(torch.__version__),transformers=transformers.__version__,card=torch.musa.get_device_name(),
             hidden=model.lm_head.in_features,gate_width=fold.width,sketch_width=WIDTH,padded=fold.padded,
             schedule=schedule["fits"]["merged"]["phase"],permutation_sample=fold.perm[:,:4].tolist(),
             sign_sample=fold.sign[:,:4].float().tolist())
        for domain,i,meta,cpu in cases:
            test=domain in ("wiki_test","pg19")
            if test:
                original=held[domain,i]
                if original["token_sha256"]!=token_digest(cpu) or original["meta"]!=meta:
                    raise ValueError("different held document")
                seed=original["seed"]
            else:
                seed=(185100 if domain=="fit" else 185300)+i
            ids=cpu.to("musa")
            pos=torch.arange(len(ids)-1,device=ids.device)
            freq=model.freqs_cis.index_select(1,pos)
            e,_=model.embed_inputs(ids[None,:-1],position_ids=pos)
            h0=initial(model,e,seed)
            h=h0
            for t in range(1,9):
                h=step(model,h,e,freq,t)
            teacher,deep=readout(model,h,freq)
            activations=[]
            def grab(module,inputs):
                activations.append(inputs[0][0])
            with merged.apply(),four.apply(),mlp.register_forward_pre_hook(grab):
                h=h0
                for t,g in enumerate(schedule["fits"]["merged"]["phase"],1):
                    h=step(model,h,e*g,freq,t)
                shallow,scores=readout(model,h,freq)
            if len(activations)!=4:
                raise ValueError("wrong recurrent site or number of loop features")
            features=fold.features(activations,test)
            check={}
            if test:
                if deep.argmax(-1).tolist()!=teacher_choices[domain,i]:
                    raise ValueError("teacher differs from E114")
                mask=(previous["domain"]==domain)&(previous["document"]==i)
                at=previous["position"][mask]
                ind=torch.tensor(at,device=e.device)
                q,p=deep[ind].log_softmax(-1),scores[ind].log_softmax(-1)
                kl=(q.exp()*(q-p)).sum(-1).cpu().numpy()
                error=float(np.abs(kl-previous["merged_q4_phase__kl"][mask]).max())
                chosen=scores[ind].argmax(-1).cpu().numpy()
                if error>.000025 or not np.array_equal(chosen,previous["merged_q4_phase__top"][mask]):
                    raise ValueError("merged temporal baseline differs from E183")
                check["reference_max_kl_error"]=error
            if i==0:
                probe=activations[0][0].float().cpu().numpy()
                perm=fold.perm[0].cpu().numpy()
                signs=fold.sign[0].float().cpu().numpy()
                padded=np.pad(probe,(0,fold.padded-len(probe)))
                cpu_term=np.bincount(np.arange(len(perm))%WIDTH,weights=padded[perm]*signs,minlength=WIDTH)
                actual=fold.term(activations[0][:1],0)[0].cpu().numpy()
                error=float(np.abs(actual-cpu_term).max())
                if error>2e-4:
                    raise ValueError("independent signed scatter differed")
                check["hash_scatter_max_abs"]=error
            arrays={k:packed(v) for k,v in (features|dict(shallow=shallow,teacher=teacher)).items()}
            arrays["target"]=cpu[1:].numpy().astype(np.int32)
            path=args.scratch/f"{domain}-{i:03d}.npz"
            with path.open("xb") as archive:
                np.savez(archive,**arrays)
            total+=path.stat().st_size
            emit(kind="document",domain=domain,i=i,meta=meta,seed=seed,positions=len(pos),
                 token_sha256=token_digest(cpu),raw_sha256=digest(path),file=path.name,check=check)
            if total>.73*2**30 or torch.musa.max_memory_allocated()>30*2**30:
                raise MemoryError("registered feature or device allocation cap exceeded")
        sync("musa")
        emit(kind="complete",seconds=perf_counter()-started,features_bytes=total,peak=torch.musa.max_memory_allocated(),
             documents=len(cases),positions=sum(len(cpu)-1 for _,_,_,cpu in cases))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","books","panel","previous","metrics","schedule","checkpoint","protocol","scratch","output"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
