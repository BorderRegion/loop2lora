"""Record four signed/independent initial states with the same causal recurrent model."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from candidate_branch_capture import document_data
from candidate_margins import FourBit
from causal_control import REV, TRAIN_HASH
from folded_gate_capture import packed
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights, WEIGHTS
from midpoint_response import token_digest


def head_input(model,state,freq):
    h = model.transformer.ln_f(state)
    for i,block in enumerate(model.transformer.coda,1):
        h = block(h,freq,torch.tensor(-i),None,None)
    return model.transformer.ln_f(h)


def trajectory(model,states,e,freq,schedule,ends):
    h = states
    results = {}
    for t, gain in enumerate(schedule,1):
        h = step(model,h,e*gain,freq,t)
        if t in ends:
            results[t] = head_input(model,h,freq)
    return results


@torch.inference_mode()
def main(args):
    start = perf_counter()
    cap = read(args.capture)
    ref = np.load(args.reference,allow_pickle=False)
    if (cap[0]["revision"]!=REV or digest(args.train)!=TRAIN_HASH or digest(args.books)!=cap[0]["books_sha256"]
            or cap[0]["merged_sha256"]!=WEIGHTS or digest(args.assets/"test.parquet")!=cap[0]["test_sha256"]):
        raise ValueError("Incompatible calibration or test texts")
    model,tok = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    noise = float(model.config.test_time_noise)
    if noise != 0 or float(model.config.init_values["std"])<=0:
        raise ValueError("Initial-state symmetry is not isolated")
    merged = MergedWeights(model,args.checkpoint)
    with merged.apply():
        four = FourBit(model)
    args.scratch.mkdir(parents=True,exist_ok=True)
    total, count = 0,0
    with args.manifest.open("x",buffering=1) as log:
        def emit(**row):
            log.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=cap[0]["wiki_revision"],train_sha=TRAIN_HASH,
             books_sha=cap[0]["books_sha256"],noise=noise,std=float(model.config.init_values["std"]),
             embed_scale=float(model.emb_scale),lanes=["original","negative","independent","zero"],
             torch=str(torch.__version__),card=torch.musa.get_device_name(),seed_offset=190001,
             hashes={str(p):digest(p) for p in (args.capture,args.reference,args.checkpoint,args.protocol,Path(__file__))})
        for rec, (domain,i,meta,ids) in zip(cap[1:-1],document_data(args,tok),strict=True):
            if domain=="fit":
                continue
            path = args.features/rec["file"]
            if (rec["domain"],rec["i"],rec["meta"],rec["token_sha256"])!=(domain,i,meta,token_digest(ids)) or digest(path)!=rec["raw_sha256"]:
                raise ValueError("Mismatched prefix on original seed")
            held = domain!="validation"
            mask = (ref["domain"]==domain)&(ref["document"]==i)
            at = ref["position"][mask] if held else np.arange(len(ids)-1)
            pos = torch.arange(len(ids)-1,device="musa")
            sel = torch.tensor(at,device="musa")
            freq = model.freqs_cis.index_select(1,pos)
            e,_ = model.embed_inputs(ids.to("musa")[None,:-1],position_ids=pos)
            h0 = initial(model,e,rec["seed"])
            independent = initial(model,e,rec["seed"]+190001)
            starts = torch.cat((h0,-h0,independent,torch.zeros_like(h0)))
            embeds = e.expand(4,-1,-1).contiguous()
            original = trajectory(model,starts,embeds,freq,[1.]*8,(4,8))
            with merged.apply(),four.apply():
                low = trajectory(model,starts,embeds,freq,cap[0]["schedule"],(4,))[4]
            raw = {name:packed(h.index_select(1,sel)) for name,h in
                   (("bf4",original[4]),("bf8",original[8]),("q4",low))}
            with np.load(path,allow_pickle=False) as old:
                full_heads = [old[k] for k in ("shallow","teacher")]
                raw.update(single4=full_heads[0][at].copy(),single8=full_heads[1][at].copy())
            reference_scores = [model.lm_head(torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16).to("musa")).float().index_select(0,sel)
                                for arr in full_heads]
            tested_scores = [model.lm_head(h[0]).float().index_select(0,sel) for h in (low,original[8])]
            top_ref = [s.argmax(1).cpu().numpy() for s in reference_scores]
            if held and (not np.array_equal(top_ref[0],ref["merged_q4_phase__top"][mask])
                         or not np.array_equal(top_ref[1],ref["teacher_top"][mask])):
                raise ValueError("Original one-lane teacher/shallow token could not be replayed")
            raw.update(label=ids[1:].numpy()[at].astype(np.int32),teacher=top_ref[1].astype(np.int32),
                       shallow=top_ref[0].astype(np.int32),position=at.astype(np.int16))
            top_delta = [int((a.argmax(1)!=b.argmax(1)).sum()) for a,b in zip(reference_scores,tested_scores,strict=True)]
            kl_delta = [float((a.log_softmax(1).exp()*(a.log_softmax(1)-b.log_softmax(1))).sum(1).mean())
                        for a,b in zip(reference_scores,tested_scores,strict=True)]
            dest = args.scratch/f"{domain}-{i:03}.npz"
            with dest.open("xb") as f:
                np.savez(f,**raw)
            total += dest.stat().st_size
            count += len(at)
            cosine = float(torch.nn.functional.cosine_similarity(h0.float().flatten(),independent.float().flatten(),dim=0))
            emit(kind="document",domain=domain,i=i,seed=rec["seed"],token_sha=rec["token_sha256"],
                 positions=len(at),file=dest.name,sha=digest(dest),batch_top_diff=top_delta,
                 batch_kl_delta=kl_delta,independent_cosine=cosine)
        sync("musa")
        peak = torch.musa.max_memory_allocated()
        if count!=1664 or total>300*2**20 or peak>22*2**30:
            raise ValueError(f"Registered capture limits: {count}, {total}, {peak}")
        emit(kind="complete",positions=count,bytes=total,peak=peak,seconds=perf_counter()-start)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","books","checkpoint","capture","reference","features","protocol","scratch","manifest"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
