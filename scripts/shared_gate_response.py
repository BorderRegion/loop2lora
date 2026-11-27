"""Co-scan two recurrence histories, then separately test the two SwiGLU factors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from causal_entry_sublayers import native, score_pair
from delayed_secants import attention_history
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from middle_entry import expand
from midpoint_response import token_digest
from return_head import coda


def first_scan(model, origin, e, freq, banks):
    core=model.transformer
    first_input=torch.cat((origin,e),dim=-1)
    e_only=torch.cat((torch.zeros_like(origin),e),dim=-1)
    # The embedding-only adapter output is produced in the same matrix invocation.
    projected=core.adapter(torch.cat((first_input,first_input,e_only)))
    h, embed_part=projected[:2], projected[2:]
    branches=[]
    for ix,block in enumerate(core.core_block):
        idx=torch.tensor(len(core.prelude)+3*len(core.core_block)+ix)
        past=[torch.cat((a,b)) for a,b in zip(banks[4][ix],banks[5][ix],strict=True)]
        with attention_history([past]):
            att=block.attn(block.norm_1(h),freq,idx,None,None)
        branches.append(att[1:])
        h=block.norm_2(h+att)
        if ix<3:
            out=block.mlp(block.norm_3(h))
            branches.append(out[1:])
            h=block.norm_4(h+out)
    last=core.core_block[-1]
    gate,val=last.mlp.fc(last.norm_3(h)).chunk(2,dim=-1)
    gate=last.mlp.nonlin(gate)
    g4,g5=gate.split(1)
    v4,v5=val.split(1)
    perm=torch.as_tensor(np.random.default_rng(170000).permutation(gate.shape[-1]),device=e.device)
    shuffled_g=(g5.float()+(g4.float()-g5.float())[:,:,perm]).to(g5.dtype)
    shuffled_v=(v5.float()+(v4.float()-v5.float())[:,:,perm]).to(v5.dtype)
    # All products are ready before the single down-projection GEMM is issued.
    factors=(g4*v4,g5*v5,g4*v5,g5*v4,shuffled_g*v5,g5*shuffled_v)
    written=last.mlp.proj(torch.cat(factors))
    updates={k:written[i:i+1] for i,k in enumerate(("source","fixed","gate","value","gate_sham","value_sham"))}
    source=last.norm_4(h[:1]+updates["source"])
    return source,h[1:],embed_part,branches,g5,v5,updates


def three(model, h, e, freq, banks, cache):
    width=len(h)
    embed=e.expand_as(h).contiguous()
    for depth in range(6,9):
        with attention_history(expand(banks[depth],width)):
            h=step(model,h,embed,freq,depth)
    with attention_history(expand(cache,width)):
        return coda(model,h,freq)


def states(model,origin,e,freq,banks):
    core=model.transformer
    last=core.core_block[-1]
    a,provisional,epart,branches,g5,v5,updates=first_scan(model,origin,e,freq,banks)
    with attention_history(banks[4]):
        exact_source=step(model,origin,e,freq,4)
    if not torch.equal(a,exact_source):
        raise ValueError("joint source did not restore independent omitted pass")
    clean=[]
    with last.norm_2.register_forward_hook(lambda mod,args,out: clean.append(out)), last.mlp.register_forward_hook(
            lambda mod,args,out: clean.append(out)), attention_history(banks[5]):
        exact5=step(model,a,e,freq,5)
    clean_carrier,clean_write=clean
    if not torch.equal(last.norm_4(clean_carrier+clean_write),exact5):
        raise ValueError("SwiGLU decomposition changed sequential endpoint")
    d=e.shape[-1]
    corrected=(F.linear(a,core.adapter.weight[:,:d]).float()+epart.float()).to(e.dtype)
    full_adapter=core.adapter(torch.cat((a,e),dim=-1))
    adapter_error=float((corrected.float()-full_adapter.float()).norm()/full_adapter.float().norm())
    for i,block in enumerate(core.core_block):
        corrected=block.norm_2(corrected+branches[2*i])
        if i<3:
            corrected=block.norm_4(corrected+branches[2*i+1])
    normed=last.norm_3(corrected)
    wgate,wvalue=last.mlp.fc.weight.chunk(2,dim=0)
    new_gate=last.mlp.nonlin(F.linear(normed,wgate))
    new_value=F.linear(normed,wvalue)
    cross_gate=last.mlp.proj(new_gate*v5)
    cross_value=last.mlp.proj(g5*new_value)
    fresh=last.mlp(normed)
    paths=dict(late4=last.norm_4(provisional+updates["fixed"]),source=a,late5=exact5)
    for name,update in updates.items():
        if name!="fixed":
            paths["parallel_"+name]=last.norm_4(provisional+update)
        paths["carry_"+name]=last.norm_4(corrected+update)
    paths.update(recalc_gate=last.norm_4(corrected+cross_gate),recalc_value=last.norm_4(corrected+cross_value),
                 recalc_full=last.norm_4(corrected+fresh),
                 true_carrier_fixed=last.norm_4(clean_carrier+updates["fixed"]),
                 true_carrier_gate=last.norm_4(clean_carrier+updates["gate"]),
                 true_carrier_value=last.norm_4(clean_carrier+updates["value"]),
                 cheap_carrier_true_write=last.norm_4(corrected+clean_write))
    difference=lambda x,y: (x.float()-y.float()).norm(dim=-1)[0]
    original=difference(provisional,clean_carrier)
    new=difference(corrected,clean_carrier)
    return paths,dict(split_adapter_relative=adapter_error,provisional_error=original.tolist(),replay_error=new.tolist())


@torch.inference_mode()
def run(args):
    start=perf_counter()
    ref,prior=read(args.reference),read(args.earlier)
    if (ref[0]["revision"]!=prior[0]["revision"] or prior[0]["reference_sha256"]!=digest(args.reference)
            or prior[-1]["kind"]!="complete" or ref[0]["test_sha256"]!=digest(args.assets/"test.parquet")):
        raise ValueError("prerequisites differ")
    model,_=load_model(args.assets/"huginn","musa")
    core=model.transformer
    if core.adapter.bias is not None or model.config.test_time_noise:
        raise ValueError("linear adapter or recurrence changed")
    docs=[r for r in ref if r["kind"]=="document"]
    archived=[r for r in prior if r["kind"]=="document"]
    physical=dict(state_adapter=core.adapter.weight.numel(),single_factor=core.core_block[-1].mlp.fc.weight.numel(),
                  down=2*core.core_block[-1].mlp.proj.weight.numel())
    if physical!={"state_adapter":55756800,"single_factor":189235200,"down":189235200}:
        raise ValueError("unexpected BF16 physical size")
    with args.output.open("x",buffering=1) as out:
        def emit(**record):
            out.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=ref[0]["revision"],wiki_revision=ref[0]["wiki_revision"],physical_bytes=physical,
             protocol_sha256=digest(args.protocol),earlier_sha256=digest(args.earlier),
             reference_sha256=digest(args.reference),script_sha256=digest(Path(__file__)),
             torch=str(torch.__version__),device=torch.musa.get_device_name())
        for row,old in zip(docs,archived,strict=True):
            ids=torch.tensor(row["tokens"])
            if token_digest(ids)!=old["token_sha256"] or row["seed"]!=old["seed"]:
                raise ValueError("changed token panel")
            e,origin,freq,banks,cache,teacher=native(model,ids,row["seed"])
            paths,check=states(model,origin,e,freq,banks)
            names=list(paths)
            pair=torch.tensor(old["pair"],device=e.device)
            labels=ids[1:].to(e.device)
            lp=teacher.log_softmax(-1)
            quality={}
            for start_at in range(0,len(names),8):
                part=names[start_at:start_at+8]
                logits=three(model,torch.cat([paths[n] for n in part]),e,freq,banks,cache)
                for i,name in enumerate(part):
                    quality[name]=score_pair(logits[i],lp,labels,pair)
            for name,previous in (("late4","initial"),("late5","255")):
                for field in ("kl","nll","chosen","margin"):
                    if not np.allclose(quality[name][field],old["metrics"][previous][field],rtol=0,atol=2e-5):
                        raise ValueError(f"joint scan failed archived {name} {field}")
            emit(kind="document",index=row["index"],corpus=row["corpus"],i=row["i"],seed=row["seed"],
                 token_sha256=old["token_sha256"],metrics=quality,checks=check)
        sync("musa")
        if out.tell()>5*2**20:
            raise ValueError("archive beyond limit")
        emit(kind="complete",documents=len(docs),positions=len(docs)*64,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","reference","earlier","protocol","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
