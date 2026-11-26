"""Compare equal-budget recurrent attention schedules and transfer excluded attention mass."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from evaluate import metrics
from huginn_runtime import article_panel
from ouro_frontier import load_ouro


REV = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
WIKI_HASH = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
BOOKS_HASH = "df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56"
ARMS = ("window","early","even","geometry","reverse","even_replay","geometry_replay")
HIGH = (6,15,18)
LOW = (0,3,23)


def digest(ids):
    return hashlib.sha256(ids.cpu().numpy().astype("<i8").tobytes()).hexdigest()


def documents(args,tok):
    wiki = args.assets/"test.parquet"
    if hashlib.sha256(wiki.read_bytes()).hexdigest()!=WIKI_HASH or hashlib.sha256(args.books.read_bytes()).hexdigest()!=BOOKS_HASH:
        raise ValueError("changed evaluation source")
    wiki_docs = [("wiki",i,ids,meta) for i,(meta,ids) in enumerate(article_panel(wiki,tok,512,6,63211))]
    huginn = AutoTokenizer.from_pretrained(args.assets/"huginn",local_files_only=True)
    books = json.loads(args.books.read_text())["records"]
    book_docs = []
    for i in range(2,8):
        row = books[i]
        passage = huginn.decode(row["tokens"],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        ids = torch.tensor(tok.backend_tokenizer.encode(passage,add_special_tokens=False).ids[320:833])
        if len(ids)!=513:
            raise ValueError("incomplete book window")
        meta = dict(source_sha256=row["sha256"],id=row["id"],ouro_offset=320,
                    text_sha256=hashlib.sha256(passage.encode()).hexdigest())
        book_docs.append(("pg19",i,ids,meta))
    return [doc for pair in zip(wiki_docs,book_docs,strict=True) for doc in pair]


def full_visits(schedule,layer):
    if schedule=="early":
        return (1,2)
    if schedule in ("geometry","reverse"):
        high,low = (HIGH,LOW) if schedule=="geometry" else (LOW,HIGH)
        if layer in high:
            return (1,3,4)
        if layer in low:
            return (1,)
    return (1,3)


class Layout:
    def __init__(self,length,device):
        if length%16:
            raise ValueError("expected complete 16-token blocks")
        self.length = length
        positions = torch.arange(length,device=device)
        self.key = positions[None,:]
        self.query = positions[:,None]
        self.causal = self.key<=self.query
        self.block = positions//16
        self.near = self.causal & ((self.block[None,:]==0)|(self.block[None,:]>=self.block[:,None]-1))
        blocks = torch.arange(length//16,device=device)
        self.remote_blocks = (blocks[None,:]>0)&(blocks[None,:]<self.block[:,None]-1)
        self.sparse_counts = self.near.sum(-1)+16*self.remote_blocks.any(-1)
        self.full_counts = positions+1
        self.windows = {}
        for parity in (0,1):
            count = (self.full_counts+self.sparse_counts+parity)//2
            sinks = self.full_counts.clamp(max=16)
            start = self.full_counts-count+sinks
            self.windows[parity] = self.causal & ((self.key<16)|(self.key>=start[:,None]))
            if not torch.equal(self.windows[parity].sum(-1),count):
                raise ValueError("window budget mismatch")

    def support(self,probability):
        n = self.length
        mass = probability.view(1,probability.shape[1],n,n//16,16).sum(-1)
        chosen = mass.masked_fill(~self.remote_blocks,-1.).argmax(-1)
        return self.near | (self.causal & (self.block[None,:]==chosen.unsqueeze(-1)))


class ScheduledRead:
    def __init__(self,name,layout,check=False):
        self.replay = name.endswith("_replay")
        self.schedule = name.removesuffix("_replay")
        self.layout = layout
        self.check = check
        self.visits = [0]*24
        self.memory = {}
        self.full_calls = 0
        self.split_errors = []

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        layer = module.layer_idx
        self.visits[layer] += 1
        depth = self.visits[layer]
        scores = (q@k.transpose(-1,-2))*scaling
        scores = scores+mask[:,:,:,:k.shape[2]]
        if self.schedule!="window" and depth in full_visits(self.schedule,layer):
            self.full_calls += 1
            probabilities = scores.float().softmax(-1)
            output = probabilities.to(v.dtype)@v
            if depth<4:
                support = self.layout.support(probabilities)
                if self.check and not torch.equal(support.sum(-1),self.layout.sparse_counts.expand_as(support.sum(-1))):
                    raise ValueError("sparse read budget mismatch")
                mass,omitted = None,None
                if self.replay:
                    lost = probabilities.masked_fill(support,0.)
                    mass = lost.sum(-1,keepdim=True)
                    omitted = lost.to(v.dtype)@v
                    if self.check:
                        kept = scores.float().masked_fill(~support,-torch.inf).softmax(-1).to(v.dtype)@v
                        rec = (1-mass)*kept.float()+omitted.float()
                        rel = (rec-output.float()).norm()/output.float().norm()
                        self.split_errors.append(rel)
                self.memory[layer] = support,mass,omitted
        else:
            if self.schedule=="window":
                support = self.layout.windows[depth%2]
            else:
                support,mass,omitted = self.memory[layer]
            probabilities = scores.float().masked_fill(~support,-torch.inf).softmax(-1)
            output = probabilities.to(v.dtype)@v
            if self.replay:
                output = ((1-mass)*output.float()+omitted.float()).to(v.dtype)
        return output.transpose(1,2).contiguous(),None


def candidate(model,source,x,name,layout,check=False):
    read = ScheduledRead(name,layout,check)
    with patch.object(source,"eager_attention_forward",read):
        _,states,_ = model.model(input_ids=x,use_cache=False)
    if read.visits!=[4]*24 or read.full_calls!=(0 if name=="window" else 48):
        raise ValueError("unbalanced layer-loop schedule")
    return model.lm_head(states[-1][:,-128:]).float(),read


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    if json.loads(args.manifest.read_text())["revision"]!=REV:
        raise ValueError("wrong model")
    model,tok,source = load_ouro(args.ouro,args.device)
    docs = documents(args,tok)
    layout = Layout(512,args.device)
    full = int(layout.full_counts[-128:].sum())
    sparse = int(layout.sparse_counts[-128:].sum())
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,wiki=WIKI_HASH,books=BOOKS_HASH,arms=ARMS,
              length=512,score_tail=128,block_size=16,full48_sparse48_pairs=(full+sparse)*48,
              full96_pairs=full*96,heads=16,torch=str(torch.__version__))
        for doc_num,(corpus,i,ids,meta) in enumerate(docs):
            write(kind="document",corpus=corpus,i=i,token_sha256=digest(ids),metadata=meta)
            x = ids[:-1].to(args.device)[None]
            labels = ids[-128:].to(args.device)
            _,states,_ = model.model(input_ids=x,use_cache=False)
            native = [model.lm_head(h[:,-128:]).float().log_softmax(-1) for h in states[2:]]
            for name,lp in zip(("native3","native4"),native,strict=True):
                write(kind="article",corpus=corpus,i=i,arm=name,**metrics(lp,native[-1],labels))
            for name in ARMS:
                check = doc_num==0 and name=="geometry_replay"
                logits,read = candidate(model,source,x,name,layout,check)
                write(kind="article",corpus=corpus,i=i,arm=name,
                      **metrics(logits.log_softmax(-1),native[-1],labels))
                if check:
                    worst = torch.stack(read.split_errors).max().item()
                    altered = x.clone()
                    altered[:,-32:] = altered[:,-32:].flip(-1)
                    second,_ = candidate(model,source,altered,name,layout)
                    causal = (second[:,:-32]-logits[:,:-32]).abs().max().item()
                    write(kind="check",reconstruction_relative_rms=worst,causal_logit_error=causal)
                    if worst>.011 or causal!=0.:
                        raise ValueError("anchor decomposition or causality failed")
            print("scored",corpus,i,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","manifest","assets","books","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
