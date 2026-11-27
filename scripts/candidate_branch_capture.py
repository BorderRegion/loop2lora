"""Read all paid recurrent branch responses along the actual final shortlist rows."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from candidate_margins import FourBit, documents, readout
from causal_control import REV, TRAIN_HASH
from gate_curvature import ordered_candidates
from huginn_runtime import article_panel, initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights, WEIGHTS
from midpoint_response import token_digest


def unpack(array, device):
    return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).to(device)


def document_data(args, tok):
    train = article_panel(args.train,tok,80,96,185001)
    valid = article_panel(args.train,tok,64,12,185002,exclude_titles=[m["article"] for m,_ in train])
    for group, panel in (("fit",train),("validation",valid)):
        for i,(meta,ids) in enumerate(panel):
            yield group,i,meta,ids
    yield from documents(args,tok)


def record_updates(model, embeds, state, freq, schedule):
    writes, names = [], []
    def hook(slot):
        def remember(module, args, value):
            names.append(slot)
            writes.append(value[0])
        return remember
    with ExitStack() as stack:
        for layer, block in enumerate(model.transformer.core_block):
            for branch, module in enumerate((block.attn, block.mlp)):
                stack.enter_context(module.register_forward_hook(hook(2*layer+branch)))
        for t, gain in enumerate(schedule, 1):
            state = step(model,state,embeds*gain,freq,t)
    if names != list(range(8))*4:
        raise ValueError("Different order of recurrent writes")
    return state, torch.stack(writes, dim=-1)


def fields_for_doc(model, writes, scores, deep, labels):
    selected, ids = ordered_candidates(scores)
    ids, selected = ids[:, :9].contiguous(), selected[:, :9].contiguous()
    words = model.lm_head.weight[ids].float()
    states = writes.float()
    aligned = torch.bmm(words,states)
    shifted = aligned.clone()
    shifted[0,:,:24] = 0.
    shifted[1:,:,:24] = torch.bmm(words[1:],states[:-1,:,:24].contiguous())
    # Check the raw dot products before candidate-centering and FP16 storage.
    probe = min(3,len(ids)-1)
    reference = words[probe].cpu().double().numpy() @ states[probe].cpu().double().numpy()
    wrong_ref = words[probe].cpu().double().numpy() @ states[probe-1,:,:24].cpu().double().numpy()
    error = max(np.abs(reference-aligned[probe].cpu().numpy()).max(),
                np.abs(wrong_ref-shifted[probe,:,:24].cpu().numpy()).max())
    def center(x):
        return (x-x.mean(1,keepdim=True)).reshape(len(x),9,4,8)
    aligned, shifted = center(aligned), center(shifted)
    if error > .002 or not torch.equal(aligned[:,:,3],shifted[:,:,3]):
        raise ValueError(f"Misaligned real/previous candidate projection: {error}")
    lp,lq = scores.log_softmax(1),deep.log_softmax(1)
    p,q = lp.exp(),lq.exp()
    def masses(prob):
        head = prob.gather(1,ids[:,:-1])
        return torch.cat((head,1-head.sum(1,keepdim=True)),dim=1)
    out = dict(aligned=aligned.half(),shifted=shifted.half(),ids=ids.int(),scores=selected,
        teacher=deep.argmax(1).int(), target=labels.int(),p=masses(p),q=masses(q),
        base_nll=-lp.gather(1,labels[:,None])[:,0],base_kl=(q*(lq-lp)).sum(1))
    return {k:v.cpu().numpy() for k,v in out.items()},float(error)


@torch.inference_mode()
def main(args):
    started = perf_counter()
    cap = read(args.previous)
    held = np.load(args.held,allow_pickle=False)
    if (cap[0]["revision"]!=REV or digest(args.train)!=TRAIN_HASH or digest(args.books)!=cap[0]["books_sha256"]
            or digest(args.assets/"test.parquet")!=cap[0]["test_sha256"] or cap[0]["merged_sha256"]!=WEIGHTS):
        raise ValueError("Model or data source changed")
    model,tok = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    merged = MergedWeights(model,args.checkpoint)
    with merged.apply():
        four = FourBit(model)
    rows,checks = [],[]
    for rec, (domain,i,meta,cpu) in zip(cap[1:-1],document_data(args,tok),strict=True):
        path = args.features / rec["file"]
        if ((domain,i,meta)!=(rec["domain"],rec["i"],rec["meta"]) or token_digest(cpu)!=rec["token_sha256"]
                or digest(path)!=rec["raw_sha256"]):
            raise ValueError("Different causal prefix, ordering or saved teacher")
        with np.load(path,allow_pickle=False) as raw:
            old = unpack(raw["shallow"],"musa")
            teacher = unpack(raw["teacher"],"musa")
        cpu = cpu.to("musa")
        pos = torch.arange(len(cpu)-1,device=cpu.device)
        freq = model.freqs_cis.index_select(1,pos)
        e,_ = model.embed_inputs(cpu[None,:-1],position_ids=pos)
        h0 = initial(model,e,rec["seed"])
        with merged.apply(),four.apply():
            h,writes = record_updates(model,e,h0,freq,cap[0]["schedule"])
            shallow,scores = readout(model,h,freq)
        if not torch.equal(shallow,old):
            raise ValueError(f"Four-loop native hidden state differs at {domain}/{i}")
        deep = model.lm_head(teacher).float()
        data,error = fields_for_doc(model,writes,scores,deep,cpu[1:])
        n = len(pos)
        data.update(domain=np.full(n,domain),document=np.full(n,i,dtype=np.int16),
                    position=np.arange(n,dtype=np.int16))
        if domain in ("wiki_test","pg19"):
            mask = (held["domain"]==domain)&(held["document"]==i)
            for a,b in ((data["teacher"],held["teacher_top"][mask]),
                        (data["ids"][:,0],held["base__top"][mask]),
                        (data["target"],held["target"][mask])):
                if not np.array_equal(a,b):
                    raise ValueError("Native candidates, true text, or teacher differ")
        if not all(np.isfinite(data[k]).all() for k in ("aligned","shifted","p","q","base_kl")):
            raise ValueError("Nonfinite recurrent observations")
        rows.append(data)
        checks.append(dict(domain=domain,i=i,sha=rec["token_sha256"],positions=n,dot_abs_error=error))
    with args.rows.open("xb") as archive:
        np.savez(archive,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    sync("musa")
    peak = torch.musa.max_memory_allocated()
    if peak>26*2**30 or args.rows.stat().st_size>40*2**20:
        raise MemoryError("Registered collection cap exceeded")
    paths = (args.previous,args.held,args.checkpoint,args.protocol,args.rows,Path(__file__))
    print(json.dumps(dict(revision=REV,wiki_revision=cap[0]["wiki_revision"],train_sha256=TRAIN_HASH,
        books_sha256=cap[0]["books_sha256"],card=torch.musa.get_device_name(),torch=str(torch.__version__),
        checks=checks,seconds=perf_counter()-started,peak_bytes=peak,
        hashes={str(p):digest(p) for p in paths}),indent=2,allow_nan=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","books","checkpoint","previous","held","features","protocol","rows"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
