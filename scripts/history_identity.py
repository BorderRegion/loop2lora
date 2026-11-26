"""Compare the causal value hull with matched value banks from other documents."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from ouro_frontier import Capture,LAYERS,load_ouro,text_documents
from value_hull import bounds


def records(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[-1]["kind"] != "complete":
        raise ValueError(f"unfinished reference: {path}")
    return rows


def restrict(coeff,allowed):
    kept = coeff*allowed
    mass = kept.sum(-1,keepdim=True)
    fallback = allowed.float()/allowed.sum(-1,keepdim=True)
    return torch.where(mass>0,kept/mass.clamp_min(1e-30),fallback)


def check_original(result,previous,indices):
    base = result["baseline"]
    def ref(key):
        return torch.tensor([previous[key][i] for i in indices],dtype=torch.float64)
    tol = 1e-5*(1+base)
    for name in ("baseline","teacher_routing"):
        if ((result[name]-ref(name)).abs()>tol).any():
            raise ValueError(f"original Ouro {name} changed")
    if ((result["distance_lower"]-ref("distance_upper")>tol).any() or
        (ref("distance_lower")-result["distance_upper"]>tol).any()):
        raise ValueError("paired original certificates disagree")


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    original = records(args.original)
    setup = original[0]
    if (tuple(setup["layers"])!=LAYERS or setup["revision"]!="574fa66cb8bf5abdc979642d01cf2b79b16bfab1"):
        raise ValueError("original Ouro panel mismatch")
    items = {(r["corpus"],r["i"]):r for r in original if r["kind"]=="document"}
    references = {(r["corpus"],r["i"],r["layer"]):r for r in original if r.get("bank")=="two"}
    limits = {c:min(r["length"] for r in items.values() if r["corpus"]==c) for c,_ in items}
    model,tokenizer,source = load_ouro(args.ouro,args.device)
    huginn = AutoTokenizer.from_pretrained(args.huginn,local_files_only=True)
    weights = {l:model.model.layers[l].self_attn.o_proj.weight.float() for l in LAYERS}
    cpu_weights = {l:w.cpu().double() for l,w in weights.items()}
    samples = defaultdict(dict)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=setup["revision"],layers=LAYERS,limits=limits,iterations=64,
              denominator="native own loop-2 to loop-4 projected attention squared change",
              arms=["own","endpoints","foreign_next","hybrid_next","foreign_half","hybrid_half"])
        for corpus,i,ids,meta in text_documents(args,huginn,tokenizer,records(args.audit)):
            original_doc = items[corpus,i]
            if any(meta[k]!=original_doc[k] for k in ("text_sha256","token_sha256","length")):
                raise ValueError("document does not reproduce")
            limit = limits[corpus]
            indices = [j for j,t in enumerate(original_doc["queries"]) if t<limit]
            pos = torch.tensor([original_doc["queries"][j] for j in indices],device=args.device)
            cap = Capture(source.eager_attention_forward,pos)
            with patch.object(source,"eager_attention_forward",cap.observe):
                model.model(input_ids=ids[None,:-1].to(args.device),use_cache=False)
            if cap.visits != [4]*24:
                raise ValueError("incomplete Ouro trace")
            layers = {}
            for l in LAYERS:
                old,p0,_ = cap.records[2,l]
                _,p1,target = cap.records[4,l]
                layers[l] = tuple(t.cpu().contiguous() for t in (old[:,:limit],p0[:,:,:limit],p1[:,:,:limit],target))
            samples[corpus][i] = (pos,indices,layers)
            write(kind="document",corpus=corpus,i=i,queries=pos.tolist(),indices=indices,**meta)
        del cap
        for corpus,docs in samples.items():
            order = sorted(docs)
            length = limits[corpus]
            for n,i in enumerate(order):
                pos,indices,layers = docs[i]
                slots = torch.arange(length,device=args.device)[None,:]
                causal = slots<=pos[:,None]
                endpoints = (slots==0)|(slots==pos[:,None])
                interior = causal & ~endpoints
                for l in LAYERS:
                    own,p0,p1,target = [t.to(args.device).float() for t in layers[l]]
                    def solve(arm,donor,values,allowed,base,route):
                        result = bounds(values,~allowed,target,weights[l],base,route,64,cpu_weights[l])
                        if arm=="own":
                            check_original(result,references[corpus,i,l],indices)
                        write(kind="hull",corpus=corpus,i=i,layer=l,arm=arm,donor=donor,
                              **{k:v.tolist() for k,v in result.items()})
                    solve("own",i,own,causal,p0,p1)
                    solve("endpoints",i,own,endpoints,restrict(p0,endpoints),restrict(p1,endpoints))
                    for donor_kind,offset in (("next",1),("half",len(order)//2)):
                        donor = order[(n+offset)%len(order)]
                        foreign = docs[donor][2][l][0].to(args.device).float()
                        solve("foreign_"+donor_kind,donor,foreign,causal,p0,p1)
                        values = torch.cat((foreign,own),dim=1)
                        allowed = torch.cat((interior,endpoints),dim=-1)
                        if not torch.equal(allowed.sum(-1),causal.sum(-1)):
                            raise ValueError("mismatched history size")
                        base = torch.cat((p0*interior,p0*endpoints),dim=-1)
                        route = torch.cat((p1*interior,p1*endpoints),dim=-1)
                        solve("hybrid_"+donor_kind,donor,values,allowed,base,route)
                print("certified",corpus,i,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","huginn","scratch","books","audit","original","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
