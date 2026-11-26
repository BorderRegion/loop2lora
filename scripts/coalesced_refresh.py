"""Execute exactly the same selected query rows through fewer causal attention partitions."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import real_row_refresh
import recurrent_prefill
from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from real_row_refresh import SparseBuild, flash
from recurrent_prefill import quality, run_request
from refresh_interval_bound import fixed, greedy


class QueryGroups:
    def __init__(self, groups, device):
        self.groups=[]
        packed=0
        for rs in groups:
            lo,hi=rs[0][0],rs[-1][1]
            count=sum(b-a for a,b in rs)
            index=None
            if count!=hi-lo:
                if len(rs)>64:
                    offsets=[i-lo for a,b in rs for i in range(a,b)]
                    index=torch.tensor(offsets,device=device)
                else:
                    index=torch.cat([torch.arange(a-lo,b-lo,device=device) for a,b in rs])
            self.groups.append((packed,packed+count,lo,hi,index))
            packed+=count
        self.count=packed

    def __call__(self,q,k,v,scale):
        if q.shape[2]!=self.count:
            raise ValueError("incorrect packed layout")
        parts=[]
        for start,end,lo,hi,index in self.groups:
            query=q[:,:,start:end]
            if index is None:
                local_q=query
            else:
                local_q=q.new_zeros((q.shape[0],q.shape[1],hi-lo,q.shape[-1]))
                local_q.index_copy_(2,index,query)
            local,lse=flash(local_q,k[:,:,lo:hi],v[:,:,lo:hi],True,scale)
            if index is not None:
                local=local.index_select(2,index)
                lse=lse.index_select(2,index)
            if lo:
                prior,pse=flash(query,k[:,:,:lo],v[:,:,:lo],False,scale)
                weight=(pse.float()-lse.float()).sigmoid()[...,None]
                local=(local.float()+weight*(prior.float()-local.float())).to(q.dtype)
            parts.append(local)
        return torch.cat(parts,2) if len(parts)>1 else parts[0]


def check_groups(device):
    generator=torch.Generator().manual_seed(82001)
    q,k,v=[torch.randn(1,4,512,128,generator=generator).to(device,torch.bfloat16) for _ in range(3)]
    groups=[[(0,64)],[(128,192),(256,320),(384,512)]]
    rows=torch.cat([torch.arange(a,b,device=device) for group in groups for a,b in group])
    query=q.index_select(2,rows)
    raw=(query.float()@k.float().transpose(-1,-2))*128**-.5
    raw.masked_fill_(torch.arange(512,device=device)>rows[:,None],-torch.inf)
    ref=raw.softmax(-1)@v.float()
    diff=QueryGroups(groups,device)(query,k,v,128**-.5).float()-ref
    return dict(relative=float(diff.norm()/ref.norm()),max_abs=float(diff.abs().max()))


class Execution:
    def __init__(self,device,prices,selector="mass",fixed_planner=None):
        self.sparse=SparseBuild("split",device)
        self.prices=prices
        self.selector=selector
        self.fixed_planner=fixed_planner
        self.last={}

    def __call__(self,model,source,ids,capacity,arm):
        self.last={}
        if arm in ("three","native","separate"):
            result=self.sparse(model,source,ids,capacity,"mass" if arm=="separate" else arm)
            self.last=self.sparse.last.copy()
            if arm=="separate":
                self.last["groups"]=self.last["runs"]
            return result
        if arm not in ("fixed","greedy"):
            raise ValueError("unknown execution plan")
        plan=None
        def grouped(q,k,v,runs,scale,backend):
            nonlocal plan
            if plan is None:
                if arm=="fixed":
                    groups=self.fixed_planner(runs) if self.fixed_planner else fixed(runs,512)
                else:
                    groups=greedy(runs,self.prices["pair_cost_s"],self.prices["overhead_per_run_s"])
                plan=QueryGroups(groups,q.device)
            return plan(q,k,v,scale)
        with patch.object(real_row_refresh,"active_attention",grouped):
            result=self.sparse(model,source,ids,capacity,self.selector)
        self.last=dict(**self.sparse.last,groups=len(plan.groups),spans=[[r[2],r[3]] for r in plan.groups])
        return result


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    originals=read(args.reference)
    geometry=read(args.ranking)
    measured=json.loads(args.measured.read_text())
    prices=json.loads(args.prices.read_text())
    if not (prices["revision"]==measured["revision"]==geometry[0]["revision"]==originals[0]["revision"]==REV):
        raise ValueError("different checkpoint")
    n=originals[0]["prefix"]
    docs={r["name"]:r for r in originals if r["kind"]=="document"}
    targets={r["i"]:r["indices"]["mass"] for r in geometry if r["kind"]=="ranking"}
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        probe=check_groups(args.device)
        emit(kind="setup",revision=REV,prefix=n,prices_from=prices["price_source"],torch=str(torch.__version__),
             device=torch.musa.get_device_name(),check=probe)
        if probe["relative"]>.012 or probe["max_abs"]>.025:
            emit(kind="complete",seconds=perf_counter()-start,reason="explicit mask mismatch")
            return
        model,tok,source=load_ouro(args.ouro,args.device)
        engine=Execution(args.device,prices)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            doc=docs[name]
            if (offset,digest(cpu),cpu[n:].tolist())!=(doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different text")
            order=(("native","three","separate","fixed","greedy") if not i else
                   ("native","greedy","separate","fixed","three"))
            ids=cpu.to(args.device)
            if not i:
                # Warm the native kernels before recording the first full timing.
                tiny,_=real_row_refresh.native_build(model,source,ids[:1024],1088,"three")
                del tiny
            tick=perf_counter()
            emit(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"],arms=order)
            outputs={}
            with patch.object(recurrent_prefill,"build",engine):
                for arm in order:
                    preds,timing=run_request(model,source,ids,n,arm,args.device)
                    outputs[arm]=preds
                    metric=quality(preds,outputs["native"],cpu[n:])
                    meta=engine.last
                    if arm in ("separate","greedy","fixed"):
                        if meta["block_ids"]!=targets[i]:
                            raise ValueError("new execution changed the selected history")
                        if arm!="separate":
                            policy="greedy" if arm=="greedy" else "gap512"
                            if meta["spans"]!=prices["books"][name]["cases"]["measured"][policy]["spans"]:
                                raise ValueError("online grouping differs from price model")
                    if arm in ("native","three","separate"):
                        target=measured["books"][name]["arms"]["mass" if arm=="separate" else arm]
                        if abs(target["kl"]-metric["kl"])>.001 or abs(target["nll_excess"]-metric["nll_excess"])>.002:
                            raise ValueError("different native or separate control")
                    emit(kind="arm",i=i,arm=arm,**metric,**timing,refresh=meta)
                    print(i,arm,round(metric["kl"],5),round(timing["total_s"],3),flush=True)
            for arm in ("fixed","greedy"):
                check=quality(outputs[arm],outputs["separate"],cpu[n:])
                agreement=int((outputs[arm][1:].argmax(-1)==outputs["separate"][1:].argmax(-1)).sum())
                emit(kind="equivalence",i=i,arm=arm,token_kl=check["token_kl"],top_matches=agreement)
            elapsed=perf_counter()-tick
            emit(kind="document_complete",i=i,seconds=elapsed)
            if not i and elapsed>110:
                break
        emit(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for path in ("ouro","texts","panel","reference","ranking","measured","prices","output"):
        parser.add_argument(path,type=Path)
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
