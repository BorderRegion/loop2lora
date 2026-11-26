"""Distill a two-pass decoder by reading the coupled change in old tokens' keys and values."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch

from attention_drives import COUNT, LAYERS, PREFIX, compare, documents
from layer_history import REV, digest
from ouro_frontier import load_ouro


def history_weights(early, late, a, b, c):
    drift = late-early
    routing = early+a*drift
    deep = b*routing+c*drift
    return routing-deep, deep


def verify_algebra():
    generator = torch.Generator().manual_seed(65506)
    def draw(*shape):
        return torch.randn(*shape,generator=generator,dtype=torch.float64)
    pe, pl = draw(3,4,7).softmax(-1), draw(3,4,7).softmax(-1)
    ve, vl = draw(3,7,6), draw(3,7,6)
    a,b,c = [draw(3,1,1) for _ in range(3)]
    e,l = history_weights(pe,pl,a,b,c)
    explicit = ((1-a)*pe+a*pl)@((1-b)*ve+b*vl) + c*((pl-pe)@(vl-ve))
    error = (e@ve+l@vl-explicit).abs().max().item()
    if error > 1e-10:
        raise ValueError("incorrect two-read factorization")
    return error


@torch.no_grad()
def prepare(model, source, cpu, device):
    bank = []
    native = source.eager_attention_forward
    def capture(module,q,k,v,mask,*args,**kwargs):
        if module.layer_idx != len(bank)%LAYERS:
            raise ValueError("incorrect history order")
        bank.append((k.detach(),v.detach()))
        return native(module,q,k,v,mask,*args,**kwargs)
    ids = cpu[:-1].to(device)
    with patch.object(source,"eager_attention_forward",capture):
        _, states, _ = model.model(input_ids=ids[None],use_cache=False)
    if len(bank) != 4*LAYERS:
        raise ValueError("missing teacher cache planes")
    logp = lambda s: model.lm_head(s).float().log_softmax(-1).detach()
    return dict(ids=ids, labels=cpu[1:], bank=bank, reference=logp(states[3][0]),
                native3=logp(states[2][0,PREFIX:]), positions=torch.arange(len(ids),device=device))


def distribution(q, k_history, self_logit, mask, scale):
    prior = ((q @ k_history.transpose(-1,-2))*scale).float().masked_fill(mask,-torch.inf)
    return torch.cat((prior,self_logit),dim=-1).softmax(-1)


def accumulate(prob, history):
    return (prob[...,:-1].to(history.dtype) @ history).float()


def predict(model, source, doc, positions, depths, parameters=None):
    h = model.model.embed_tokens(doc["ids"][positions][None])
    rotary = model.model.rotary_emb(h,positions[None])
    mask = doc["positions"][None,None,None,:] >= positions[None,None,:,None]
    for visit,depth in enumerate(depths):
        for j,layer in enumerate(model.model.layers):
            att = layer.self_attn
            norm = layer.input_layernorm(h)
            def project(matrix):
                return matrix(norm).view(1,len(positions),-1,att.head_dim).transpose(1,2)
            q,k,v = project(att.q_proj),project(att.k_proj),project(att.v_proj)
            q,k = source.apply_rotary_pos_emb(q,k,*rotary)
            # Self is appended exactly once, with K/V computed from this path's evolving current state.
            self_logit = ((q.float()*k.float()).sum(-1,keepdim=True).to(q.dtype)*att.scaling).float()
            keys,values = doc["bank"][depth*LAYERS+j]
            p = distribution(q,keys,self_logit,mask,att.scaling)
            if visit == 0 and parameters is not None:
                late_k,late_v = doc["bank"][3*LAYERS+j]
                pl = distribution(q,late_k,self_logit,mask,att.scaling)
                coeff = 2*parameters[j].tanh()
                a,b = (coeff[:,i][None,:,None,None] for i in range(2))
                c = coeff[:,2][None,:,None,None] if coeff.shape[-1] == 3 else 0.
                e,l = history_weights(p,pl,a,b,c)
                history = accumulate(e,values)+accumulate(l,late_v)
                self_prob = e[...,-1:]+l[...,-1:]
            else:
                history = accumulate(p,values)
                self_prob = p[...,-1:]
            combined = history+self_prob.to(v.dtype).float()*v.float()
            merged = combined.to(v.dtype).transpose(1,2).reshape_as(h)
            h = h+layer.input_layernorm_2(att.o_proj(merged))
            h = h+layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(h)))
        h = model.model.norm(h)
    return model.lm_head(h[0]).float().log_softmax(-1)


def teacher_kl(output, ref):
    return (ref.exp()*(ref-output)).sum(-1)


def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    if json.loads(args.manifest.read_text())["revision"] != REV:
        raise ValueError("changed checkpoint")
    check = verify_algebra()
    model,tok,source = load_ouro(args.ouro,args.device)
    model.requires_grad_(False)
    docs = {}
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),seed=65506,algebra_error=check,
              panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),prefix=PREFIX,scored=COUNT,
              train_steps=24,lr=.025,batch=32)
        for corpus,i,ids,meta in documents(args,tok):
            docs[corpus,i] = prepare(model,source,ids,args.device)
            write(kind="document",corpus=corpus,i=i,metadata=meta,token_sha256=digest(ids),
                  split="train" if i<2 else "test")
        positions = torch.arange(PREFIX,PREFIX+COUNT,device=args.device)
        # Validate all four cached planes before training any new coefficients.
        with torch.no_grad():
            for (corpus,i),doc in docs.items():
                native = predict(model,source,doc,positions,(0,1,2,3))
                differences = teacher_kl(native,doc["reference"][positions])
                avg,worst = differences.mean().item(),differences.max().item()
                write(kind="native_check",corpus=corpus,i=i,mean_kl=avg,max_kl=worst)
                if avg>=.001 or worst>=.01:
                    raise ValueError(f"native single-token fidelity failed on {corpus} {i}: {avg}, {worst}")
        heads = model.config.num_attention_heads
        params = {name:torch.nn.Parameter(torch.zeros(LAYERS,heads,size,device=args.device))
                  for name,size in (("separate",2),("coupled",3))}
        optimizers = {name:torch.optim.Adam([p],lr=.025,foreach=False) for name,p in params.items()}
        ordered = [("wiki",0),("pg19",0),("wiki",1),("pg19",1)]
        generator = torch.Generator().manual_seed(65506)
        for step in range(24):
            corpus,i = ordered[step%4]
            doc = docs[corpus,i]
            batch = (64+torch.randperm(PREFIX-64,generator=generator)[:32]).to(args.device)
            ref = doc["reference"][batch]
            log = {}
            for name,p in params.items():
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                output = predict(model,source,doc,batch,(0,3),p)
                loss = teacher_kl(output,ref).mean()
                loss.backward()
                grad_rms = p.grad.square().mean().sqrt().item()
                if not 0 < grad_rms < float("inf"):
                    raise ValueError("invalid coefficient derivative")
                log[name] = dict(kl=loss.item(),grad_rms=grad_rms)
                optimizer.step()
            write(kind="train",step=step+1,corpus=corpus,i=i,positions=batch.cpu().tolist(),scores=log)
            if step in (0,11,23):
                print("fit",step+1,{a:round(v["kl"],5) for a,v in log.items()},round(perf_counter()-start,1),flush=True)
            if step==11 and perf_counter()-start>100:
                write(kind="resource_gate",reason="12 steps exceeded 100 seconds")
                break
        write(kind="weights",steps=step+1,coefficients={n:(2*p.detach().tanh()).cpu().tolist() for n,p in params.items()})
        with torch.no_grad():
            for (corpus,i),doc in docs.items():
                if i<2:
                    continue
                ref = doc["reference"][positions].cpu()
                labels = doc["labels"][PREFIX:]
                scores = {"full4":compare(ref,ref,labels),"123":compare(doc["native3"].cpu(),ref,labels)}
                for name,depths in (("14",(0,3)),("34",(2,3)),("44",(3,3)),("134",(0,2,3))):
                    scores[name] = compare(predict(model,source,doc,positions,depths).cpu(),ref,labels)
                for name,p in params.items():
                    scores[name] = compare(predict(model,source,doc,positions,(0,3),p).cpu(),ref,labels)
                write(kind="evaluation",corpus=corpus,i=i,labels=labels.tolist(),scores=scores)
                print("test",corpus,i,{a:round(mean(v["kl"]),5) for a,v in scores.items()},flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","manifest","wiki","texts","panel","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--exclude-wiki",type=Path,nargs="+",required=True)
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
