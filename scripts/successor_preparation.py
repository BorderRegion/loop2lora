"""Collect depth-aligned and native four-sweep proposals on real eight-sweep greedy prefixes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from scipy.special import logsumexp

from causal_control import REV
from decode import ContiguousKV,run_token,starts
from huginn_runtime import article_panel,load_model,step,sync
from logit_direction import digest,read


QUESTIONS=(
    "A florist has 54 tulips and 36 roses. She puts equal numbers of each type in six boxes, then sells two boxes. How many flowers remain? Show the calculation.",
    "A tram carries 37 passengers. At the next stop 12 get off and 9 get on. At the final stop half the passengers get off. How many are still on board? Work it out step by step.",
)


def copy_word(prefix):
    """The last occurrence of the longest matching suffix whose successor has already been observed."""
    size=len(prefix)
    for length in range(min(6,size-1),0,-1):
        suffix=prefix[-length:]
        for i in range(size-length-1,-1,-1):
            if prefix[i:i+length]==suffix:
                return prefix[i+length]
    return None


class PrivateRow:
    def __init__(self,canonical,pos):
        self.canonical=canonical
        self.pos=pos

    def update(self,k,v,idx):
        hk,hv=self.canonical.tensors[int(idx)]
        return (torch.cat((hk[:,:,:self.pos],k),dim=2).contiguous(),
                torch.cat((hv[:,:,:self.pos],v),dim=2).contiguous())


def shortlist(logits,guess):
    vector=logits[0].float().cpu().numpy().astype(np.float64)
    best=np.lexsort((np.arange(len(vector)),-vector))[:16]
    z=logsumexp(vector)
    return dict(ids=best.tolist(),probabilities=np.exp(vector[best]-z).tolist(),
                copy_probability=float(np.exp(vector[guess]-z)) if guess is not None else None)


@torch.inference_mode()
def run(args):
    start=perf_counter()
    prior=read(args.reference)
    if (prior[0]["revision"]!=REV or prior[0]["test_sha256"]!=digest(args.assets/"test.parquet")
            or prior[0]["pg19_sha256"]!=digest(args.books)):
        raise ValueError("corpus or checkpoint differs")
    model,tok=load_model(args.assets/"huginn","musa")
    if model.config.test_time_noise:
        raise ValueError("the frozen model has step noise")
    excluded={d["meta"]["article"] for d in prior if d["kind"]=="document" and d["corpus"]=="wiki_test"}
    excluded.update(d["article"] for d in prior[0]["train_documents"])
    for name in ("evidence/145/panel.jsonl","evidence/146/panel.jsonl"):
        excluded.update(d["article"] for d in read(Path(name)) if d["kind"]=="prompt" and d["domain"]=="wiki")
    articles=article_panel(args.assets/"test.parquet",tok,96,2,160017,exclude_titles=excluded)
    panel=[("wiki_test",meta,ids[:-1].tolist()) for meta,ids in articles]
    for book in json.loads(args.books.read_text())["records"][:2]:
        ids=book["tokens"][864:960]
        if len(ids)!=96:
            raise ValueError("book prompt too short")
        panel.append(("pg19",{**{k:v for k,v in book.items() if k!="tokens"},"panel_offset":864},ids))
    panel.extend(("arithmetic",{"question":q},tok.backend_tokenizer.encode(q,add_special_tokens=False).ids) for q in QUESTIONS)
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=prior[0]["wiki_revision"],test_sha256=prior[0]["test_sha256"],
             pg19_sha256=prior[0]["pg19_sha256"],protocol_sha256=digest(args.protocol),reference_sha256=digest(args.reference),
             model_files={n:digest(args.assets/"huginn"/n) for n in ("config.json","raven_modeling_minimal.py","tokenizer.json")},
             torch=str(torch.__version__),transformers=transformers.__version__,device=torch.musa.get_device_name(),
             eos=tok.eos_token_id,requested=48)
        total=0
        for i,(domain,meta,prompt) in enumerate(panel):
            size=len(prompt)
            seed=160100+i
            states=starts(model,size,48,seed)
            pos=torch.arange(size+48,device="musa")
            ids=torch.tensor([prompt],device="musa")
            cache,shallow=ContiguousKV(size+48),ContiguousKV(size+48)
            captured={}
            def capture(depth,old,new,e):
                if depth in (4,8):
                    captured[depth]=new
                captured["e"]=e
                return new
            full=run_token(model,ids,states[0],pos[:size],cache,8,capture)
            word=first=int(full.argmax())
            shallow.begin(size)
            model.predict_from_latents(captured[4],cache_position=pos[:size],past_key_values=shallow)
            prefix=prompt.copy()
            outputs=[]
            for j in range(48):
                if word==tok.eos_token_id:
                    break
                prefix.append(word)
                at=pos[size+j:size+j+1]
                full=run_token(model,torch.tensor([[word]],device="musa"),states[j+1],at,cache,8,capture)
                pure=PrivateRow(cache,size+j)
                if j==0:
                    check=model.predict_from_latents(captured[8],cache_position=at,past_key_values=pure).logits[:,-1]
                    if not torch.equal(check,full):
                        raise ValueError("single-row Coda replay changed vocabulary")
                h=states[j+1]
                freq=model.freqs_cis.index_select(1,at)
                for d in range(5,9):
                    h=step(model,h,captured["e"],freq,d,pure)
                late=model.predict_from_latents(h,cache_position=at,past_key_values=pure).logits[:,-1]
                shallow.begin(1)
                early=model.predict_from_latents(captured[4],cache_position=at,past_key_values=shallow).logits[:,-1]
                candidate=copy_word(prefix)
                actual=int(full.argmax())
                emit(kind="position",i=i,j=j,word=word,chosen=actual,copy=candidate,late=shortlist(late,candidate),
                     early=shortlist(early,candidate))
                outputs.append(actual)
                word=actual
            del cache,shallow
            control=ContiguousKV(size+48)
            word=int(run_token(model,ids,states[0],pos[:size],control,8).argmax())
            if word!=first:
                raise ValueError("independent prefill differs")
            for j,actual in enumerate(outputs):
                word=int(run_token(model,torch.tensor([[word]],device="musa"),states[j+1],pos[size+j:size+j+1],control,8).argmax())
                if word!=actual:
                    raise ValueError("independent native greedy trajectory differs")
            emit(kind="prompt",i=i,domain=domain,meta=meta,ids=prompt,first=first,outputs=outputs,seed=seed)
            total+=len(outputs)
        sync("musa")
        if out.tell()>2*2**20:
            raise ValueError("evidence budget exceeded")
        emit(kind="complete",positions=total,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","reference","protocol","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
