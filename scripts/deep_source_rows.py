"""Buy two native depth passes for selected sources and measure their causal effects on later logits."""

import argparse
from contextlib import nullcontext
import json
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from candidate_margins import documents
from causal_control import REV
from delayed_secants import attention_history
from distributed_refresh import arm_result
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from midpoint_response import half, token_digest
from midpoint_response_eval import finish
from return_head import coda


LENGTH = 64
BATCH = 8


def controls(model, cpu, seed, device):
    pos = torch.arange(len(cpu)-1, device=device)
    e, _ = model.embed_inputs(cpu[None,:-1].to(device), position_ids=pos)
    h = initial(model, e, seed)[:,:LENGTH].contiguous()
    e, freq = e[:,:LENGTH].contiguous(), model.freqs_cis[:,:LENGTH]
    mids, ends, cache, reader = {}, {}, {}, []
    native = F.scaled_dot_product_attention
    for depth in range(1,9):
        kv = []
        def capture(q,k,v,*args,**kwargs):
            if depth==4 and len(kv)==1:
                reader.extend((q,k))
            kv.append((k,v))
            return native(q,k,v,*args,**kwargs)
        hook = patch.object(F,"scaled_dot_product_attention",capture) if depth in (3,4) else nullcontext()
        with hook, model.transformer.core_block[1].register_forward_hook(lambda m,a,out: mids.update({depth:out})):
            h = step(model,h,e,freq,depth)
        if kv:
            cache[depth] = kv
        ends[depth] = h
    fallback = cache[4][:2] + cache[3][2:]
    return e, freq, ends, mids, fallback[2:] + fallback + fallback[:2], reader


def extra(model, point, e, freq):
    h = half(model,point,freq,2,4,4)
    h = step(model,h,e,freq,5)
    h = model.transformer.adapter(torch.cat((h,e),dim=-1))
    return half(model,h,freq,0,2,6)


def paid_rows(model, midpoint, e, freq, fallback, selected):
    at = torch.tensor(selected, device=e.device, dtype=torch.long)
    if not len(at):
        return midpoint
    if len(at)==LENGTH:
        return extra(model,midpoint,e,freq)
    if sorted(set(selected))!=list(selected):
        raise ValueError("sparse source positions must be unique and chronological")
    native = F.scaled_dot_product_attention
    calls = 0
    def attend(q,k,v,*args,**kwargs):
        nonlocal calls
        old_k, old_v = fallback[calls]
        calls += 1
        full_k = old_k.clone().index_copy_(2,at,k)
        full_v = old_v.clone().index_copy_(2,at,v)
        # Separate prefix slices make the exact allowable keys explicit for every source.
        parts = [native(q[:,:,j:j+1].contiguous(),full_k[:,:,:t+1].contiguous(),
                        full_v[:,:,:t+1].contiguous(), is_causal=False)
                 for j,t in enumerate(selected)]
        return torch.cat(parts,dim=2)
    with patch.object(F,"scaled_dot_product_attention",attend):
        retained = extra(model,midpoint.index_select(1,at),e.index_select(1,at),freq.index_select(1,at))
    if calls!=8:
        raise ValueError("two extra passes must consume eight history slots")
    return midpoint.clone().index_copy_(1,at,retained)


def read_proxy(q, k, freq):
    # Replay previously observed queries at mirrored future RoPE offsets using only the known recent keys.
    q,k = q[0].float(), k[0].float()
    pos = torch.arange(LENGTH,device=q.device)
    addresses = pos[:,None] - torch.arange(7,-1,-1,device=q.device)[None,:]
    keys = k[:,addresses.clamp_min(0)]
    score = torch.zeros(LENGTH,device=q.device)
    count = torch.zeros_like(score)
    for lag in (1,2,4):
        old = q[:,(pos-lag).clamp_min(0)].unflatten(-1,(-1,2))
        c,s = freq[0,2*lag,0].float().unbind(-1)
        moved = torch.stack((old[...,0]*c-old[...,1]*s,old[...,1]*c+old[...,0]*s),dim=-1).flatten(-2)
        lp = (moved.unsqueeze(-2)*keys).sum(-1) / sqrt(q.shape[-1])
        lp = lp.masked_fill(addresses[None,:,:]<0,-torch.inf)
        score += lp.softmax(-1)[:,:,-1].mean(0) * (pos>=lag)
        count += (pos>=lag)
    return (score/count.clamp_min(1)).cpu().numpy()


def online_quarters(scores):
    result = []
    for base in range(0,len(scores),4):
        for t in range(base,base+4):
            past = scores[max(0,t-32):t]
            remaining = base+4-t
            if remaining==1 or len(past)==0 or scores[t] >= np.quantile(past,1-1/remaining):
                result.append(t)
                break
    return result


def consumer(model, midpoint, e, freq):
    suffix = half(model,midpoint,freq,2,4,6)
    state = step(model,suffix,e,freq,7)
    return coda(model,state,freq)


def source_effects(model, base, single, e, freq, target):
    mid = base.expand(BATCH,-1,-1).contiguous()
    embeds = e.expand_as(mid).contiguous()
    baseline = consumer(model,mid,embeds,freq).log_softmax(-1)
    response = []
    before_max = 0.
    lane = torch.arange(BATCH,device=e.device)
    for start in range(0,LENGTH,BATCH):
        positions = start+lane
        trial = mid.clone()
        trial[lane,positions] = single[0,positions]
        lp = consumer(model,trial,embeds,freq).log_softmax(-1)
        improvement = (target[None]*(lp-baseline)).sum(-1)
        before = torch.arange(LENGTH,device=e.device)[None,:] < positions[:,None]
        before_max = max(before_max,float(improvement[before].abs().max()))
        response.append(improvement.cpu().numpy())
    if before_max>1e-6:
        raise ValueError(f"source changed an earlier query: {before_max:g}")
    return np.concatenate(response), before_max


@torch.inference_mode()
def run(args):
    start = perf_counter()
    old = read(args.previous)
    docs = {(r["corpus"],r["i"]):r for r in old if r["kind"]=="document" and r["i"]<4}
    scores = {(r["corpus"],r["i"],r["arm"]):r for r in old if r["kind"]=="arm" and r["i"]<4 and r["arm"].startswith("native")}
    if (old[0]["revision"]!=REV or old[-1].get("positions")!=3584
            or old[0]["wiki_test_sha256"]!=digest(args.assets/"test.parquet")
            or old[0]["pg19_panel_sha256"]!=digest(args.books)):
        raise ValueError("source data changed")
    model,tok = load_model(args.assets/"huginn",args.device)
    count = 0
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup", revision=REV,wiki_revision=old[0]["wiki_revision"],
             wiki_test_sha256=old[0]["wiki_test_sha256"],pg19_panel_sha256=old[0]["pg19_panel_sha256"],
             previous_sha256=digest(args.previous),protocol_sha256=digest(args.protocol),
             torch=str(torch.__version__),transformers=transformers.__version__,device=torch.musa.get_device_name(),
             length=LENGTH,source_batch=BATCH)
        for corpus,i,meta,cpu in documents(args,tok):
            if i>=4:
                continue
            doc=docs[corpus,i]
            if token_digest(cpu)!=doc["token_sha256"] or doc["meta"]!=meta:
                raise ValueError("archive differs")
            e,freq,ends,mids,fallback,reader = controls(model,cpu,doc["seed"],args.device)
            lp = {n:coda(model,ends[n],freq)[0] for n in (4,5,6,7,8)}
            teacher = lp[8].log_softmax(-1)
            prob = teacher.exp()
            pair = torch.tensor(doc["pair"][:LENGTH],device=e.device)
            labels = cpu[1:LENGTH+1].to(e.device)
            def event(**row):
                emit(corpus=corpus,i=i,**row)
            def record(name, logits):
                values = arm_result(logits,teacher,prob,pair,labels)
                event(kind="arm",arm=name,**values)
                return values
            previous_agreement = {}
            for depth,logits in lp.items():
                r = record(f"native{depth}",logits)
                past = scores[(corpus,i,f"native{depth}")]
                previous_agreement[depth] = dict(matches=sum(a==b for a,b in zip(r["chosen"],past["chosen"][:LENGTH],strict=True)),
                    max_kl=max(abs(a-b) for a,b in zip(r["kl"],past["kl"][:LENGTH],strict=True)))
            base, base_kv = finish(model,mids[4],e,freq)
            all_mid = paid_rows(model,mids[4],e,freq,fallback,list(range(LENGTH)))
            all_scores,_ = finish(model,all_mid,e,freq)
            if not torch.equal(base,lp[5]) or not torch.equal(all_mid,mids[6]) or not torch.equal(all_scores,lp[7]):
                raise ValueError("native endpoints differ")
            audits = [] if i==0 else None
            with attention_history(fallback,audits):
                isolated = extra(model,mids[4],e,freq)
            deviations = []
            for position in (0,21,63):
                check = paid_rows(model,mids[4],e,freq,fallback,[position])[0,position].float()
                deviations.append(float((check-isolated[0,position].float()).norm()/check.norm()))
            if max(deviations)>.045:
                raise ValueError(f"independent single-source disagreement {deviations}")
            gain, leak = source_effects(model,mids[4],isolated,e,freq,prob)
            move = ((mids[4].float()-mids[3].float()).norm(dim=-1)/mids[4].float().norm(dim=-1))[0].cpu().numpy()
            priority = read_proxy(*reader,freq)
            routes = {f"phase{phase}":list(range(phase,LENGTH,4)) for phase in range(4)}
            routes.update(movement=online_quarters(move), read=online_quarters(priority),
                combined=online_quarters(move*priority),
                hindsight_self=(np.arange(0,LENGTH,4)+gain.diagonal().reshape(-1,4).argmax(1)).tolist(),
                hindsight_total=(np.arange(0,LENGTH,4)+gain.sum(1).reshape(-1,4).argmax(1)).tolist())
            for name,chosen in routes.items():
                if len(chosen)!=LENGTH//4 or any(t//4!=j for j,t in enumerate(chosen)):
                    raise ValueError("route spent a different quota")
                z = paid_rows(model,mids[4],e,freq,fallback,chosen)
                logits,history = finish(model,z,e,freq)
                record(name,logits)
                at = torch.tensor(chosen,device=e.device)
                gifted = mids[4].clone().index_copy_(1,at,mids[6].index_select(1,at))
                record(name+"_teacher_rows",consumer(model,gifted,e,freq)[0])
                if name in ("combined","hindsight_total"):
                    current,_=finish(model,z,e,freq,base_kv)
                    past,_=finish(model,mids[4],e,freq,history)
                    record(name+"_current",current)
                    record(name+"_past",past)
            event(kind="document",meta=meta,seed=doc["seed"],source_token_sha256=doc["token_sha256"],
                  prefix_token_sha256=token_digest(cpu[:LENGTH+1]),labels=labels.tolist(),pair=pair.tolist(),
                  previous_native=previous_agreement, absent_past_max=leak, single_mid_relative=deviations,
                  attention_audits=audits or [], single_gain=gain.tolist(), movement=move.tolist(),
                  read_score=priority.tolist(),selected=routes)
            count += LENGTH
        if count!=512 or out.tell()>4*2**20:
            raise ValueError("position or evidence budget differs")
        sync(args.device)
        emit(kind="complete",positions=count,seconds=perf_counter()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","previous","protocol","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="musa")
    run(parser.parse_args())
