"""Separate the history keys, values and head-write policy in E129's distributed refresh."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from torch.nn import functional as F

from candidate_margins import documents
from causal_control import REV
from distributed_refresh import advance, arm_result, native_observations, relative, verify_arm, weight_statistics
from gate_curvature import ordered_candidates
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from return_head import coda


@dataclass(frozen=True)
class Plan:
    components: str
    selected: bool
    neurons: int
    shift: int = 0
    all_queries: bool = False


PLANS = dict(anchor=Plan("",False,4480), new_k=Plan("k",False,4480), new_v=Plan("v",False,4480),
             new_kv=Plan("kv",False,4480), write_k=Plan("k",True,4040), write_v=Plan("v",True,4040),
             write_kv=Plan("kv",True,3600), shifted_kv=Plan("kv",True,3600,shift=23),
             full=Plan("kv",False,17920,all_queries=True))


def current_plane(attn, x, freq, component):
    d=attn.chunks[0]
    offset=d if component=="k" else 2*d
    z=F.linear(x,attn.Wqkv.weight[offset:offset+d]).unflatten(-1,(attn.n_head,attn.head_dim))
    if component=="k":
        z=(z+attn.qk_bias[1:]).to(z.dtype)
        rotate=attn.forward.__globals__["apply_rotary_emb_complex_like"]
        z=rotate(z,z,freq)[0]
    return z.transpose(1,2)


def coverage(q, k, reading, writing):
    n=q.shape[2]
    positions=torch.arange(n,device=q.device)
    scores=(q.float()@k.float().transpose(-1,-2)) * (q.shape[-1]**-.5)
    allowed=positions[:,None]>=positions[None,:]
    p=scores.masked_fill(~allowed,float("-inf")).softmax(-1)
    past=allowed.tril(-1)
    active=reading.transpose(1,2).unsqueeze(-1)
    fresh=writing.transpose(1,2).unsqueeze(-2)
    seen=p*past*active
    uniform=(fresh*past).sum(-1) / positions.clamp_min(1)
    pick=active[...,0] & (positions>0)
    return torch.stack(((seen*fresh).sum(),seen.sum(),(uniform*pick).sum(),pick.sum(),
                        (active[...,0]*p.diagonal(dim1=-2,dim2=-1)).sum(),active.sum()))


def write_check(attn, x, freq, q, anchor, result, reading, writing, components):
    worst=[0.,0.,0.]
    reads=0
    for t in (0,min(41,x.shape[1]-1)):
        for h in (int(reading[0,t].nonzero()[0]),int((~reading[0,t]).nonzero()[0])):
            expected=[v[0,h,:t+1].clone() for v in anchor]
            words=writing[0,:t+1,h].nonzero().flatten()
            if len(words):
                for j,component in enumerate(("k","v")):
                    if component not in components:
                        continue
                    start=(j+1)*attn.chunks[0]+h*attn.head_dim
                    w=attn.Wqkv.weight[start:start+attn.head_dim]
                    value=F.linear(x.index_select(1,words),w).unflatten(-1,(1,attn.head_dim))
                    if j==0:
                        value=(value+attn.qk_bias[1:,:,h:h+1]).to(value.dtype)
                        rotate=attn.forward.__globals__["apply_rotary_emb_complex_like"]
                        value=rotate(value,value,freq.index_select(1,words))[0]
                    expected[j][words]=value[0,:,0]
            real=[v[0,h,:t+1] for v in result]
            for j in range(2):
                untouched=~writing[0,:t+1,h] if ("k","v")[j] in components else torch.ones_like(writing[0,:t+1,h])
                if not torch.equal(real[j][untouched],anchor[j][0,h,:t+1][untouched]):
                    raise ValueError("changed an unwritten causal row")
                worst[j]=max(worst[j],relative(real[j],expected[j]))
            # Compare independent prefix assembly at precisely one query/head.
            query=q[0,h,t:t+1].float()
            def value(pair):
                p=((query @ pair[0].float().T)*attn.head_dim**-.5).softmax(-1)
                return p@pair[1].float()
            worst[2]=max(worst[2],relative(value(real),value(expected)))
            reads+=1
    if max(worst)>.03:
        raise ValueError(f"sliced causal source mismatch {worst}")
    return dict(reads=reads,max_relative=worst)


class HistoryWriter:
    def __init__(self, plan, audit):
        self.plan=plan
        self.audit=audit
        self.counts=[]
        self.checks=[]

    def __call__(self, layer, attn, x, freq, anchor, q, reading):
        plan=self.plan
        if not plan.components:
            return anchor
        writing=reading.roll(plan.shift,dims=-1) if plan.shift else reading
        mask=writing.transpose(1,2).unsqueeze(-1)
        outputs=[]
        for j,component in enumerate(("k","v")):
            plane=anchor[j]
            if component in plan.components:
                now=current_plane(attn,x,freq,component)
                plane=torch.where(mask,now,plane) if plan.selected else now
            outputs.append(plane)
        if plan.selected:
            self.counts.append(coverage(q,outputs[0],reading,writing))
            if self.audit:
                self.checks.append(dict(layer=layer,**write_check(attn,x,freq,q,anchor,outputs,reading,writing,plan.components)))
        return tuple(outputs)


@torch.inference_mode()
def run(args):
    start=perf_counter()
    torch.set_num_threads(6)
    ref,prev=read(args.reference),read(args.previous)
    setup=ref[0]
    if (prev[-1]["kind"]!="complete" or ref[-1]["kind"]!="complete" or setup["revision"]!=REV
            or digest(args.reference)!=prev[0]["reference_sha256"] or digest(args.books)!=setup["pg19_panel_sha256"]
            or digest(args.assets/"test.parquet")!=setup["wiki_test_sha256"]):
        raise ValueError("different model or source")
    docs={(r["corpus"],r["i"]):r for r in ref if r["kind"]=="document"}
    old={(r["corpus"],r["i"],r["arm"]):r for r in prev if r["kind"]=="arm"}
    model,tok=load_model(args.assets/"huginn",args.device)
    blocks=model.transformer.core_block
    stats=[weight_statistics(b) for b in blocks]
    n=0
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
        emit(kind="setup",revision=REV,wiki_revision=setup["wiki_revision"],wiki_test_sha256=setup["wiki_test_sha256"],
             pg19_panel_sha256=setup["pg19_panel_sha256"],reference_sha256=digest(args.reference),previous_sha256=digest(args.previous),
             torch=str(torch.__version__),transformers=transformers.__version__,device=torch.musa.get_device_name(),
             plans={name:asdict(plan) for name,plan in PLANS.items()},matrix_bytes=prev[0]["matrix_bytes"])
        for corpus,i,meta,cpu in documents(args,tok):
            doc=docs[corpus,i]
            tokhash=hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if tokhash!=doc["token_sha256"] or meta!=doc["meta"] or cpu[1:].tolist()!=doc["labels"]:
                raise ValueError("source tokens differ")
            def event(**row):
                emit(corpus=corpus,i=i,**row)
            labels=cpu[1:].to(args.device)
            e,freq,h4,kv,states0,natives=native_observations(model,cpu,doc["seed"],args.device)
            pair=ordered_candidates(natives[4])[1][:,:2]
            teacher=natives[8].log_softmax(-1)
            prob=teacher.exp()
            event(kind="document",seed=doc["seed"],token_sha256=tokhash,labels=labels.tolist(),pair=pair.tolist())
            for depth,values in natives.items():
                label=f"native{depth}"
                result=arm_result(values,teacher,prob,pair,labels)
                verify_arm(result,old[corpus,i,label],(corpus,i,label))
                event(kind="arm",arm=label,**result)
            for name,plan in PLANS.items():
                mode="full" if plan.all_queries else "spread"
                h,states=h4,states0
                for k in (1,2):
                    writer=HistoryWriter(plan,audit=i==0)
                    h,states,_,_=advance(blocks,model.transformer.adapter,e,h,freq,kv,states,stats,mode,
                                         history_reader=writer,ffn_count=plan.neurons)
                    score=arm_result(coda(model,h,freq)[0],teacher,prob,pair,labels)
                    control=f"spread{k}" if name=="anchor" else f"native{4+k}" if name=="full" else None
                    if control:
                        verify_arm(score,old[corpus,i,control],(corpus,i,name,k))
                    event(kind="arm",arm=f"{name}{k}",**score)
                    counts=torch.stack(writer.counts).sum(0).tolist() if writer.counts else []
                    event(kind="history",plan=name,k=k,coverage_counts=counts,checks=writer.checks)
            n+=len(labels)
        sync(args.device)
        if n!=3584 or out.tell()>8*2**20:
            raise ValueError("position count or evidence budget differs")
        emit(kind="complete",positions=n,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","reference","previous","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
