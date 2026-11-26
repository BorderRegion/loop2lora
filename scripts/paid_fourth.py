"""Test fourth-loop refresh conditional on the actually computed sparse third loop."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

from core_depth_report import read
from layer_history import REV, digest
from observable_history import decode_path
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from recurrent_prefill import quality
from refresh_fidelity import agreement, retained_values
from request_budget import prefill


def extrapolate(second, third, fourth_at_anchors, anchors):
    delta = third.float()-second.float()
    past = delta.index_select(2,anchors)
    future = fourth_at_anchors.float()-third.index_select(2,anchors).float()
    numerator = (past*future).sum((0,2,3))
    denominator = past.square().sum((0,2,3))
    alpha = numerator/denominator.clamp_min(1e-12)
    candidate = (third.float()+alpha[None,:,None,None]*delta).to(third.dtype)
    candidate.index_copy_(2,anchors,fourth_at_anchors)
    return candidate,alpha


def install(bank, rows, paid, truth, anchors, mode):
    end = bank.prefix-1
    stats = []
    for l in range(24):
        for c in range(2):
            second = bank.buffers[24+l][c][:,:,:end]
            third = paid[l][c]
            actual = truth[l][c]
            dst3,dst4 = (bank.buffers[d*24+l][c][:,:,:end] for d in (2,3))
            for dst in (dst3,dst4):
                dst.copy_(second)
            dst3.index_copy_(2,rows,third)
            if mode=="paid":
                value = third
            elif mode=="exact4":
                value = actual
            elif mode=="anchors":
                value = third.index_copy(2,anchors,actual.index_select(2,anchors))
            elif mode=="transfer":
                value,alpha = extrapolate(second.index_select(2,rows),third,actual.index_select(2,anchors),anchors)
                # Scoring excludes the privileged calibration rows.
                error = (value.float()-actual.float()).square().sum((0,2,3))
                identity = (third.float()-actual.float()).index_fill_(2,anchors,0).square().sum((0,2,3))
                stats.append(dict(layer=l,component=c,alpha=alpha.tolist(),held_error_ratio=(error/identity.clamp_min(1e-12)).tolist()))
            else:
                raise ValueError("unknown fourth-loop rule")
            dst4.index_copy_(2,rows,value)
    return stats


def check():
    from types import SimpleNamespace
    generator = torch.Generator().manual_seed(10501)
    second = torch.randint(-8,8,(1,3,9,4),generator=generator).float()
    delta = torch.randint(-5,5,second.shape,generator=generator).float()
    delta[:,2]=0
    third = second+delta
    expected = torch.tensor([2.,-.5,0.])
    true = third+expected[None,:,None,None]*delta
    anchors = torch.tensor([0,3,6])
    pred,alpha = extrapolate(second,third,true.index_select(2,anchors),anchors)
    if not torch.equal(alpha,expected) or not torch.equal(pred,true):
        raise ValueError("incorrect held-out extrapolation")
    rows = torch.tensor([0,1,2,4,6,7,8,10,11])
    buffer = torch.full((1,3,16,4),999.).index_copy_(2,rows,second)
    bank = SimpleNamespace(prefix=13,buffers=[[buffer.clone(),buffer.clone()] for _ in range(96)])
    for mode in ("paid","exact4","anchors","transfer"):
        install(bank,rows,[[third,third]]*24,[[true,true]]*24,anchors,mode)
        fourth = true if mode in ("exact4","transfer") else third.clone()
        if mode=="anchors":
            fourth.index_copy_(2,anchors,true.index_select(2,anchors))
        for d in range(4):
            wanted = buffer if d<2 else buffer.index_copy(2,rows,third if d==2 else fourth)
            if any(not torch.equal(v,wanted) for pair in bank.buffers[24*d:24*(d+1)] for v in pair):
                raise ValueError("changed unselected, tail, or third-depth rows")


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    check()
    if args.check:
        print("recovered signed per-head coefficients, fallback at zero, and all bank addresses")
        return
    start = perf_counter()
    prior = read(args.reference)
    if prior[0]["revision"]!=REV or json.loads(args.panel.read_text())["seed"]!=76001:
        raise ValueError("different model or panel")
    docs = {r["i"]:r for r in prior if r["kind"]=="document"}
    old = {(r["i"],r["arm"]):r for r in prior if r["kind"]=="arm"}
    n = prior[0]["prefix"]
    reason = None
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,device=torch.musa.get_device_name(),prefix=n,keep=8192,anchors=1024,
             seed=76001,panel_sha256=prior[0]["panel_sha256"],torch=str(torch.__version__),transformers=transformers.__version__)
        model,tok,source = load_ouro(args.ouro,args.device)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=2)):
            tick = perf_counter()
            ids = cpu.to(args.device)
            doc = docs[i]
            if (name,offset,digest(cpu),cpu[n:].tolist())!=(doc["name"],doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different book")
            blocks = doc["blocks"]
            anchor_blocks = blocks[3::8]
            emit(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"],
                 blocks=blocks,anchor_blocks=anchor_blocks)
            rows,paid = retained_values(model,source,ids,n,blocks,args.device)
            actual_rows = torch.tensor([j for b in anchor_blocks for j in range(64*b,64*b+64)],device=ids.device)
            anchors = torch.searchsorted(rows,actual_rows)
            if len(anchors)!=1024 or not torch.equal(rows[anchors],actual_rows):
                raise ValueError("invalid equal-budget anchors")
            bank,_ = prefill(model,source,ids[:n],len(ids),"musa_flash",1)
            teacher = decode_path(model,source,bank,ids,args.device)
            m = quality(teacher,teacher,cpu[n:])
            emit(kind="arm",i=i,arm="native",**m)
            if not agreement(m,old[i,"native"]):
                reason="native control mismatch"
                break
            truth = [[v.index_select(2,rows) for v in pair] for pair in bank.buffers[72:96]]
            measured = {}
            for arm in ("paid","exact4","anchors","transfer"):
                stats = install(bank,rows,paid,truth,anchors,arm)
                pred = decode_path(model,source,bank,ids,args.device)
                m = quality(pred,teacher,cpu[n:])
                measured[arm] = m
                emit(kind="arm",i=i,arm=arm,**m)
                if stats:
                    emit(kind="transfer",i=i,stats=stats)
                print(i,arm,round(m["kl"],5),round(m["nll_excess"],4),flush=True)
                if arm=="paid" and not agreement(m,old[i,"paid"]):
                    reason="paid control mismatch"
                if arm=="exact4" and (m["kl"]>min(.02,.8*measured["paid"]["kl"]) or m["nll_excess"]>.05):
                    reason="accurate fourth on paid third misses gate"
                if arm=="transfer" and (m["kl"]>min(.02,.8*measured["anchors"]["kl"]) or m["nll_excess"]>.05):
                    reason="anchor transfer misses gate"
                if reason:
                    break
            elapsed = perf_counter()-tick
            if not reason and not i and elapsed>100:
                reason="first book time limit"
            emit(kind="document_complete",i=i,seconds=elapsed,reason=reason)
            if reason:
                break
            del bank,truth,paid
            torch.musa.empty_cache()
        emit(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference"):
        parser.add_argument(name,type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
