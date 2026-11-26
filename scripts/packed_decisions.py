"""Measure counterfactual retrieval on fresh books, issuing the entire known question at once."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from cache_layout import PaddedFull
from current_blocks import BlockMeans
from huginn_runtime import sync
from layer_history import REV, digest
from lookup_questions import INSTRUCTION, select
from natural_lookup import QueryBank
from ouro_decode import decode
from ouro_frontier import load_ouro
from paired_retrieval import CAPACITY, PREFIX
from prefill_dependencies import source_ids
from prompt_kv import last_prompt
from real_row_refresh import flash, native_build
from recurrent_prefill import SharedPromptReader


def questions(args, tok):
    entries = list(source_ids(args,tok))
    tokens = [cpu[:PREFIX].tolist() for _,_,cpu in entries]
    counts = [Counter(tuple(x[j:j+12]) for j in range(len(x)-11)) for x in tokens]
    instruction = tok.backend_tokenizer.encode(INSTRUCTION,add_special_tokens=False).ids
    books, contexts = [], []
    for i,(name,offset,cpu) in enumerate(entries):
        base = cpu[:PREFIX]
        for attempt in range(16):
            seed = 89001+32*i+attempt
            qs = select(tokens[i],counts[i],counts[1-i],tok,instruction,i,random.Random(seed))
            changed = base.clone()
            for q in qs:
                changed[q["position"]] = q["foil"]
            positions = (base!=changed).nonzero().flatten().tolist()
            if (len(positions)==8 and sorted(base[positions].tolist())==sorted(changed[positions].tolist()) and
                    all(changed[q["position"]-12:q["position"]].tolist()==list(q["quote_ids"]) for q in qs)):
                break
        else:
            raise ValueError("could not construct a frequency-preserving text intervention")
        for q in qs:
            if len(q["tail_ids"])!=29 or int(base[q["position"]])!=q["gold"]:
                raise ValueError("question or answer token changed")
        books.append(dict(name=name,char_offset=offset,token_sha256=digest(cpu),variants=[digest(base),digest(changed)],
                          query_seed=seed,positions=positions,questions=qs))
        contexts.append((base,changed))
    return dict(revision=REV,prefix=PREFIX,instruction=INSTRUCTION,books=books),contexts


class Layout:
    def __init__(self, prefix, length, device):
        if prefix%16 or length>32:
            raise ValueError("the directory does not include later materialized question blocks")
        self.prefix = prefix
        self.pos = torch.arange(prefix,prefix+length,device=device)
        self.local = (self.pos//16-1)*16
        columns = torch.arange(prefix+length,device=device)
        self.causal = columns<=self.pos[:,None]
        self.near = self.causal & ((columns<16)|(columns>=self.local[:,None]))
        blocks = torch.arange(prefix//8,device=device)
        self.remote = (blocks>=2)&(blocks<self.local[:,None]//8)

    def mask(self, scores, policy, keep):
        ranked = scores.masked_fill(~self.remote,-torch.inf).topk(keep,dim=-1).indices
        chosen = torch.zeros_like(scores,dtype=torch.bool).scatter_(-1,ranked,True)
        mask = self.near.expand(scores.shape[0],-1,-1).clone()
        mask[:,:,:self.prefix] |= chosen.repeat_interleave(8,dim=-1)
        if policy in ("last","previous"):
            row = -1 if policy=="last" else -2
            mask[:,row] = self.causal[row]
        return mask


def check_layout():
    n,l,h = 128,21,3
    layout = Layout(n,l,"cpu")
    gen = torch.Generator().manual_seed(89001)
    scores = torch.randn(h,l,n//8,generator=gen)
    values = torch.randn(n+l,3,generator=gen)
    for policy in ("wide","last","previous"):
        mask = layout.mask(scores,policy,4)
        for head in range(h):
            for j in range(l):
                pos = n+j
                local = (pos//16-1)*16
                blocks = sorted(range(2,local//8),key=lambda b:-float(scores[head,j,b]))[:4]
                want = set(range(16))|set(range(local,pos+1))|{8*b+v for b in blocks for v in range(8)}
                if (policy=="last" and j==l-1) or (policy=="previous" and j==l-2):
                    want = set(range(pos+1))
                if mask[head,j].nonzero().flatten().tolist()!=sorted(want):
                    raise ValueError("wrong local, remote or decision addresses")
        changed = values.clone()
        changed[-1] += 20
        altered_scores = scores.clone()
        altered_scores[:,-1] = -scores[:,-1]
        after = layout.mask(altered_scores,policy,4)
        if not torch.equal(mask[:,:-1],after[:,:-1]) or not torch.equal(
                mask[:,:-1].float()@values, after[:,:-1].float()@changed):
            raise ValueError("future input changed earlier readout")


def distribution_kl(ref, other):
    return float((ref.exp()*(ref-other)).sum())


class PackedRead:
    def __init__(self, layout, means, policy):
        self.layout,self.means,self.policy = layout,means,policy
        self.masks = {}
        self.count = 0

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        depth,layer = divmod(self.count,24)
        self.count += 1
        if layer!=module.layer_idx or mask is not None or dropout:
            raise ValueError("unexpected packed attention call")
        layout = self.layout
        end = layout.causal.shape[1]
        k,v = k[:,:,:end],v[:,:,:end]
        if self.policy=="flash":
            n = layout.prefix
            past,pse = flash(q,k[:,:,:n],v[:,:,:n],False,scaling)
            local,lse = flash(q,k[:,:,n:],v[:,:,n:],True,scaling)
            weight = (pse.float()-lse.float()).sigmoid()[...,None]
            out = (local.float()+weight*(past.float()-local.float())).to(q.dtype)
        else:
            allowed = layout.causal
            if self.policy!="eager":
                if depth==0:
                    means = self.means.buffers[layer][0][:,:,:layout.prefix//8]
                    score = ((q@means.transpose(-2,-1))*scaling)[0]
                    self.masks[layer] = layout.mask(score,self.policy,512)
                allowed = self.masks[layer]
            scores = ((q@k.transpose(-2,-1))*scaling).masked_fill_(~allowed,-torch.inf)
            out = scores.float().softmax(-1).to(v.dtype)@v
        return out.transpose(1,2).contiguous(),None


def packed(model,source,bank,means,tokens,policy,device,reader_factory=PackedRead):
    sync(device)
    start = perf_counter()
    x = torch.tensor(tokens,device=device)
    layout = Layout(bank.prefix,len(tokens),device)
    reader = reader_factory(layout,means,policy)
    model.model.total_ut_steps = 4
    with patch.object(source,"eager_attention_forward",reader):
        _,states,_ = model.model(input_ids=x[None],past_key_values=QueryBank(bank,len(tokens)),use_cache=True,
                                 position_ids=layout.pos[None],cache_position=layout.pos,
                                 attention_mask={"full_attention":None})
        lp = model.lm_head(states[-1][0,-1:])[0].float().log_softmax(-1).cpu()
    sync(device)
    return lp,perf_counter()-start


def sequential_reference(model,source,bank,tokens,device):
    reader = SharedPromptReader(bank,model,device)
    dense = PaddedFull()
    for i,t in enumerate(tokens):
        pos = bank.prefix+i
        bank.pos = pos
        at = torch.tensor([pos],device=device)
        x = torch.tensor([[t]],device=device)
        reader.begin(pos)
        with patch.object(source,"eager_attention_forward",reader):
            scores = decode(model,bank,x,at,4)
        if reader.count!=96:
            raise ValueError("incomplete ordinary wide read")
    wide = scores.float().log_softmax(-1).cpu()
    dense.begin(pos)
    with patch.object(source,"eager_attention_forward",dense):
        last = decode(model,bank,x,at,4).float().log_softmax(-1).cpu()
    return wide,last


@torch.inference_mode()
def main(args):
    begin = perf_counter()
    torch.set_num_threads(8)
    check_layout()
    if json.loads(args.panel.read_text())["seed"]!=89001 or json.loads(args.model_manifest.read_text())["revision"]!=REV:
        raise ValueError("different data or model")
    tok = AutoTokenizer.from_pretrained(args.ouro,local_files_only=True)
    spec,contexts = questions(args,tok)
    if args.prepare:
        with args.questions.open("x") as file:
            file.write(json.dumps(spec,indent=2)+"\n")
        return
    if not args.output or json.loads(args.questions.read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("unfrozen questions")
    model,_,source = load_ouro(args.ouro,args.device)
    selected = None
    with args.output.open("x",buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,torch=str(torch.__version__),device=torch.musa.get_device_name(),prefix=PREFIX,
             questions_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest(),width=4096)
        reason = None
        for i,book in enumerate(spec["books"]):
            book_time = perf_counter()
            emit(kind="document",i=i,name=book["name"],variants=book["variants"])
            for swap,cpu in enumerate(contexts[i]):
                tick = perf_counter()
                ids = cpu.to(args.device)
                bank,_ = native_build(model,source,ids,CAPACITY,"native")
                last_prompt(model,source,bank,ids)
                sync(args.device)
                built = perf_counter()
                means = BlockMeans(SimpleNamespace(prefix=bank.prefix,buffers=bank.buffers[:24]),keys_only=True)
                sync(args.device)
                emit(kind="material",i=i,swap=swap,build_s=built-tick,index_s=perf_counter()-built,cache_bytes=bank.bytes())
                first = book["questions"][0]["tail_ids"]
                ref,_ = packed(model,source,bank,means,first,"eager",args.device)
                try:
                    fast,_ = packed(model,source,bank,means,first,"flash",args.device)
                    equiv = distribution_kl(ref,fast)
                except (RuntimeError,NotImplementedError) as exc:
                    fast,equiv = None,None
                    emit(kind="kernel_unavailable",i=i,swap=swap,message=str(exc).splitlines()[0][:200])
                if selected is None:
                    timings = {"eager":[],"flash":[]}
                    for policy in ("eager","flash","flash","eager"):
                        if policy=="flash" and (equiv is None or equiv>.005):
                            continue
                        _,t = packed(model,source,bank,means,first,policy,args.device)
                        timings[policy].append(t)
                    selected = min((p for p,ts in timings.items() if ts),key=lambda p:median(timings[p]))
                    emit(kind="backend",times=timings,selected=selected)
                emit(kind="dense_check",i=i,swap=swap,kl=equiv)
                if selected=="flash" and (equiv is None or equiv>.005):
                    reason = "dense numerical check"
                    break
                if not swap:
                    seq = sequential_reference(model,source,bank,first,args.device)
                    changes = {p:distribution_kl(s,packed(model,source,bank,means,first,p,args.device)[0])
                               for p,s in zip(("wide","last"),seq,strict=True)}
                    emit(kind="sequence_check",i=i,kl=changes)
                    if max(changes.values())>.012:
                        reason = "packed and sequential mismatch"
                        break
                policies = ("full","wide","last","previous")
                for j,q in enumerate(book["questions"]):
                    shift = (j+swap+i)%4
                    ordered = policies[shift:]+policies[:shift]
                    preds,times = {},{}
                    for p in ordered:
                        preds[p],times[p] = packed(model,source,bank,means,q["tail_ids"],selected if p=="full" else p,args.device)
                    gold,foil = (q["foil"],q["gold"]) if swap else (q["gold"],q["foil"])
                    scores = {p:dict(gold=gold,foil=foil,gold_logp=float(v[gold]),foil_logp=float(v[foil]),
                                     margin=float(v[gold]-v[foil]),rank=1+int((v>v[gold]).sum()),top=int(v.argmax()),
                                     kl=distribution_kl(preds["full"],v),seconds=times[p]) for p,v in preds.items()}
                    emit(kind="answer",i=i,swap=swap,query=q["id"],order=ordered,arms=scores)
                del means,bank
                torch.musa.empty_cache()
                duration = perf_counter()-tick
                emit(kind="variant_complete",i=i,swap=swap,seconds=duration)
                print(i,swap,round(duration,2),selected,flush=True)
                if swap==0 and duration>68:
                    reason = "first variant time"
                    break
            if reason is None and i==0 and perf_counter()-book_time>130:
                reason = "first book time"
            emit(kind="document_complete",i=i,seconds=perf_counter()-book_time,reason=reason)
            if reason:
                break
        emit(kind="complete",seconds=perf_counter()-begin,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("ouro","texts","panel","model_manifest","questions"):
        p.add_argument(key,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--prepare",action="store_true")
    main(p.parse_args())
