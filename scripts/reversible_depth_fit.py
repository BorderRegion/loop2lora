"""Fit a common generator and freely fitted horizon operators using the identical trajectory."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from antithetic_loop_capture import head_input
from causal_control import REV
from future_step_fit import save_weights, stacked, token_kl
from huginn_runtime import load_model, sync
from logit_direction import digest, read
from reversible_depth import DepthCoordinates, calibrate, polynomial


@torch.no_grad()
def new_arm(name, scale, a):
    torch.manual_seed(202430)
    net = DepthCoordinates(name,scale).to("musa")
    if name=="direct":
        for k in (1,2,3):
            net.operator[k-1].copy_(polynomial(a.float(),k).bfloat16())
    else:
        net.operator[0].copy_(a)
    return net


@torch.no_grad()
def validate(model, net, data):
    totals = np.zeros(3)
    n = data["e"].shape[1]
    freq = model.freqs_cis[:,:n]
    mat = net.matrix(3)
    for i in range(len(data["e"])):
        q = {k:v[i:i+1] for k,v in data.items()}
        h = net.predict(net.anchors(q["e"],q["h4"],q["h5"]),mat)
        pred = model.lm_head(head_input(model,h,freq)[0]).float().log_softmax(-1)
        native, bf = [model.lm_head(q[key][0]).float().log_softmax(-1) for key in ("y8","bf8")]
        totals += (float(token_kl(native,pred).sum()),float(token_kl(bf,pred).sum()),
                   int((pred.argmax(-1)==bf.argmax(-1)).sum()))
    count = len(data["e"])*n
    return dict(target_kl=totals[0]/count,external_kl=totals[1]/count,external_matches=int(totals[2]))


def epoch_updates(model, net, opt, data, epoch):
    by_k = {k:[] for k in (1,2,3)}
    order = np.random.default_rng(202600+epoch).permutation(len(data["e"]))
    n = data["e"].shape[1]
    freq = model.freqs_cis[:,:n]
    for batch,start in enumerate(range(0,len(order),4)):
        ix = torch.tensor(order[start:start+4],device="musa")
        k = (1,3,2,3)[(batch+epoch)%4]
        e,h4,h5,goal = [data[s].index_select(0,ix) for s in ("e","h4","h5",f"h{5+k}")]
        sub = torch.arange(0,n,4,device="musa")[None,:]+((ix+epoch)%4)[:,None]
        lanes = torch.arange(len(ix),device="musa")[:,None]
        with torch.no_grad():
            q = model.lm_head(data[f"y{5+k}"][ix[:,None],sub]).float().log_softmax(-1)
        pred = net(e,h4,h5,k)
        feature = head_input(model,pred,freq)[lanes,sub]
        lp = model.lm_head(feature).float().log_softmax(-1)
        kl = token_kl(q,lp).mean()
        rel = (pred.float()-goal.float()).square().mean()/(h5.float()-goal.float()).square().mean().clamp_min(1e-12)
        loss = kl+.03*rel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if not torch.isfinite(grad) or not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite update at {epoch}, {batch}")
        opt.step()
        by_k[k].append((float(kl.detach()),float(rel.detach()),float(grad)))
    return {k:dict(updates=len(v),target_kl=float(np.mean(v,0)[0]),state_ratio=float(np.mean(v,0)[1]),
                   largest_grad=float(np.max(v,0)[2])) for k,v in by_k.items()}


def main(args):
    start = perf_counter()
    cap = read(args.capture)
    if (cap[0]["revision"]!=REV or cap[-1]["positions"]!=12032
            or cap[0]["hashes"][str(args.protocol)]!=digest(args.protocol)):
        raise ValueError("Different fitted trajectory")
    model,_ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    tr,va = [[r for r in cap[1:-1] if r["domain"]==d] for d in ("fit","validation")]
    if len(tr)!=96 or len(va)!=12 or {r["meta"]["article"] for r in tr}&{r["meta"]["article"] for r in va}:
        raise ValueError("Incorrect training split")
    training = stacked(args.scratch,tr,("e","h4","h5","h6","h7","h8","y6","y7","y8"),"musa")
    valid = stacked(args.scratch,va,("e","h4","h5","bf8","y8"),"musa")
    a,info = calibrate(training)
    ridge = new_arm("ridge",info["scale"],a)
    args.weights.mkdir(parents=True,exist_ok=True)
    initial = validate(model,ridge,valid)
    checksum = save_weights(args.weights/"ridge.pt",ridge.packed_weights())
    with (args.out/"fit.jsonl").open("x",buffering=1) as log:
        def emit(**r):
            log.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,calibration=info,initial=initial,ridge_sha=checksum,train_positions=7680,
             valid_positions=768,epochs=6,updates_per_epoch=24,
             hashes={str(p):digest(p) for p in (args.capture,args.protocol,Path(__file__),Path(__file__).with_name("reversible_depth.py"))})
        for arm in ("fold","direct"):
            net = new_arm(arm,info["scale"],a)
            for k in (1,2,3):
                if not torch.equal(net.matrix(k),ridge.matrix(k)):
                    raise ValueError("Different initial horizon operators")
            if validate(model,net,valid)!=initial:
                raise ValueError("Initial outputs differ")
            opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,foreach=False)
            best, best_epoch, state = initial,0,net.packed_weights()
            for epoch in range(6):
                train = epoch_updates(model,net,opt,training,epoch)
                score = validate(model,net,valid)
                if score["target_kl"]<best["target_kl"]:
                    best,best_epoch,state = score,epoch+1,net.packed_weights()
                peak = torch.musa.max_memory_allocated()
                if peak>28*2**30 or perf_counter()-start>280:
                    raise RuntimeError("Fit exceeded registered resource cap")
                emit(kind="epoch",arm=arm,epoch=epoch+1,train=train,validation=score,peak=peak,elapsed=perf_counter()-start)
            net.load_state_dict(state)
            reproduced = validate(model,net,valid)
            if reproduced!=best:
                raise ValueError("Checkpoint quality changed after reload")
            file = args.weights/(arm+".pt")
            sha = save_weights(file,state)
            emit(kind="selected",arm=arm,epoch=best_epoch,validation=reproduced,file=file.name,sha=sha)
            del opt,net
        sync("musa")
        emit(kind="complete",seconds=perf_counter()-start,peak_bytes=torch.musa.max_memory_allocated(),
             bytes=sum(p.stat().st_size for p in args.weights.glob("*.pt")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","capture","protocol","scratch","weights","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
