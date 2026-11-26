"""Intervene independently on selected-row fidelity and omitted-row depth."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers

import real_row_refresh
from coalesced_refresh import Execution
from core_depth_report import read
from layer_history import REV, digest
from observable_history import decode_path
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from recurrent_prefill import quality
from refresh_storage import CompactBank
from request_budget import prefill


ARMS = ("full_third", "omitted_exact", "selected_exact", "selected_both_depths", "paid")


def put(bank, rows, third, selected_fourth, paid, arm):
    if arm not in ARMS:
        raise ValueError("unknown substitution")
    end = bank.prefix - 1
    for layer, exact in enumerate(third):
        for c, full in enumerate(exact):
            second = bank.buffers[24+layer][c][:,:,:end]
            for d in (2,3):
                dst = bank.buffers[d*24+layer][c][:,:,:end]
                dst.copy_(full if arm in ("full_third","omitted_exact") else second)
                if arm == "full_third":
                    continue
                if arm in ("omitted_exact","paid"):
                    patch_rows = paid[layer][c]
                elif arm == "selected_both_depths" and d == 3:
                    patch_rows = selected_fourth[layer][c]
                else:
                    patch_rows = full.index_select(2,rows)
                dst.index_copy_(2,rows,patch_rows)


def check():
    n, capacity = 12, 15
    rows = torch.tensor([0, 1, 4, 8, 10])
    selected = set(rows.tolist())
    original = []
    for d in range(4):
        for layer in range(24):
            base = torch.arange(capacity).reshape(1,1,-1,1)+100*d+1000*layer
            original.append([base, -base-7])
    third = [[v[:,:,:n-1].clone() for v in pair] for pair in original[48:72]]
    fourth = [[v.index_select(2,rows) for v in pair] for pair in original[72:96]]
    paid = [[v.index_select(2,rows)+40000 for v in pair] for pair in third]
    bank = SimpleNamespace(prefix=n,buffers=[[v.clone() for v in pair] for pair in original])
    for arm in ARMS:
        put(bank,rows,third,fourth,paid,arm)
        for slot, pair in enumerate(bank.buffers):
            d, layer = divmod(slot,24)
            for c, v in enumerate(pair):
                correct = original[slot][c].clone()
                if d >= 2:
                    for j in range(n-1):
                        source = 2 if arm in ("omitted_exact","full_third") or j in selected else 1
                        if d == 3 and arm == "selected_both_depths" and j in selected:
                            source = 3
                        extra = 40000 if arm in ("omitted_exact","paid") and j in selected else 0
                        correct[:,:,j] = original[24*source+layer][c][:,:,j]+extra
                if not torch.equal(correct,v):
                    raise ValueError("substitution corrupted logical addresses")


def retained_values(model, source, ids, n, blocks, device):
    engine = Execution(device,None)
    with patch.object(real_row_refresh,"SharedPromptBank",CompactBank):
        bank,_ = engine(model,source,ids[:n],len(ids),"fixed")
    if engine.last["block_ids"] != blocks:
        raise ValueError("different real sparse selection")
    rows = torch.tensor([j for b in blocks for j in range(64*b,64*b+64) if j < n-1],device=ids.device)
    if len(rows) != 8191:
        raise ValueError("wrong persistent selected row count")
    physical = bank.maps[2][rows]
    paid = [[v.index_select(2,physical) for v in pair] for pair in bank.buffers[48:72]]
    return rows,paid


def agreement(metrics, control):
    return (metrics["top"] == control["top"] and abs(metrics["kl"]-control["kl"]) <= .001 and
            max(abs(x-y) for x,y in zip(metrics["nll"],control["nll"],strict=True)) <= .02)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    check()
    if args.check:
        print("all five interventions preserve both K/V sources, final prompt word and future tails")
        return
    start = perf_counter()
    old = read(args.reference)
    if old[0]["revision"] != REV or json.loads(args.panel.read_text())["seed"] != 76001:
        raise ValueError("different evaluation panel")
    docs = {r["i"]:r for r in old if r["kind"]=="document"}
    controls = {(r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    n = old[0]["prefix"]
    reason = None
    with args.output.open("x",buffering=1) as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,prefix=n,keep=8192,torch=str(torch.__version__),
             transformers=transformers.__version__,device=torch.musa.get_device_name(),seed=76001,
             panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest())
        model,tok,source = load_ouro(args.ouro,args.device)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=2)):
            doc = docs[i]
            if (name,offset,digest(cpu),cpu[n:].tolist()) != (
                    doc["name"],doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different document")
            tick = perf_counter()
            ids = cpu.to(args.device)
            blocks = controls[i,"fixed"]["refresh"]["block_ids"]
            emit(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),
                 blocks=blocks,labels=doc["labels"])
            torch.musa.reset_peak_memory_stats()
            rows,paid = retained_values(model,source,ids,n,blocks,args.device)
            bank,_ = prefill(model,source,ids[:n],len(ids),"musa_flash",1)
            teacher = decode_path(model,source,bank,ids,args.device)
            native = quality(teacher,teacher,cpu[n:])
            emit(kind="arm",i=i,arm="native",**native)
            if not agreement(native,controls[i,"native"]):
                reason = "native control mismatch"
                break
            exact = [[v[:,:,:n-1].clone() for v in pair] for pair in bank.buffers[48:72]]
            fourth = [[v.index_select(2,rows) for v in pair] for pair in bank.buffers[72:96]]
            metrics = {}
            for arm in ARMS:
                at = perf_counter()
                put(bank,rows,exact,fourth,paid,arm)
                lp = decode_path(model,source,bank,ids,args.device)
                m = quality(lp,teacher,cpu[n:])
                metrics[arm] = m
                emit(kind="arm",i=i,arm=arm,seconds=perf_counter()-at,**m)
                print(i,arm,round(m["kl"],5),round(m["nll_excess"],4),flush=True)
                baseline = {"full_third":"three", "paid":"fixed"}.get(arm)
                if baseline and not agreement(m,controls[i,baseline]):
                    reason = "stored baseline mismatch: "+arm
                    break
            elapsed = perf_counter()-tick
            if not reason and i==0:
                sufficient = any(metrics[a]["kl"] <= min(.02,.8*metrics["paid"]["kl"]) and
                                 metrics[a]["nll_excess"] <= .05 for a in ("selected_exact","selected_both_depths"))
                if elapsed > 105:
                    reason = "first book time limit"
                elif not sufficient:
                    reason = "exact selected histories miss continuation gate"
            emit(kind="document_complete",i=i,seconds=elapsed,reason=reason,peak_bytes=torch.musa.max_memory_allocated())
            if reason:
                break
            del paid,bank,exact,fourth
            torch.musa.empty_cache()
        emit(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference"):
        parser.add_argument(name,type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--device",default="musa")
    parser.add_argument("--check",action="store_true")
    main(parser.parse_args())
