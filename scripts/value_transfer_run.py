"""Fit and evaluate three equal-size four-pass value writers on fixed Huginn trajectories."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from causal_control import REV
from future_step_model import document
from huginn_runtime import initial, sync
from logit_direction import digest, read
from merged_frontier import WEIGHTS
from quantized_membership_capture import selected_metrics
from value_transfer import ARMS, DIM, LAYERS, Transfer, fixed_model, stream, trajectory


def data(model, record, root):
    row = document(root,record,("e","bf8","label"))
    row = {k:v.to("musa") for k,v in row.items()}
    row["h"] = initial(model,row["e"][None],record["seed"])[0]
    return row


def stacked(model, records, root):
    docs = [data(model,r,root) for r in records]
    return {k:torch.stack([r[k] for r in docs]) for k in docs[0]}


def kl(teacher, logits):
    estimated = logits.float().log_softmax(-1)
    return (teacher.exp()*(teacher-estimated)).sum(-1)


def emit(destination, **kwargs):
    destination.write(json.dumps(kwargs,separators=(",",":"),allow_nan=False)+"\n")


@torch.no_grad()
def validation(model, net, arm, docs, gains):
    losses, hits = [], 0
    for e,h,bf in zip(docs["e"],docs["h"],docs["bf8"],strict=True):
        z = trajectory(model,net,arm,h[None],e[None],gains)
        got = model.lm_head(z[0]).float()
        teacher = model.lm_head(bf).float().log_softmax(-1)
        losses.append(kl(teacher,got))
        hits += int((got.argmax(-1)==teacher.argmax(-1)).sum())
    return dict(kl=float(torch.cat(losses).double().mean()),hits=hits)


def check_peak(gib):
    used = torch.musa.max_memory_allocated()
    if used>gib*2**30:
        raise MemoryError(f"Registered memory cap exceeded: {used}")
    return used


def provenance(args, stage, cap):
    paths = [args.capture,args.protocol,Path(__file__),Path(__file__).with_name("value_transfer.py")]
    if stage=="evaluate":
        paths.extend((args.out/"fit.jsonl",args.reference))
    if stage=="fit" and args.resume_first:
        paths.extend((args.resume_first,args.out/"first_fit_runner.py.gz"))
    return dict(stage=stage,revision=REV,wiki_revision=cap[0]["wiki_revision"],train_sha=cap[0]["train_sha"],
                wiki_test_sha=cap[0]["test_sha"],pg_sha=cap[0]["pg_sha"],merged_sha=WEIGHTS,
                gains=cap[0]["gains"],torch=str(torch.__version__),transformers=transformers.__version__,
                card=torch.musa.get_device_name(),hashes={str(p):digest(p) for p in paths})


def fit(args, model, cap, start):
    gains = cap[0]["gains"]
    fit_rows = [r for r in cap[1:-1] if r["domain"]=="fit"]
    valid_rows = [r for r in cap[1:-1] if r["domain"]=="validation"]
    fit_titles = {r["meta"]["article"] for r in fit_rows}
    if len(fit_rows)!=96 or len(valid_rows)!=12 or fit_titles.intersection(r["meta"]["article"] for r in valid_rows):
        raise ValueError("Changed document split")
    train = stacked(model,fit_rows,args.scratch)
    valid = stacked(model,valid_rows,args.scratch)
    net = Transfer("musa")
    base = validation(model,net,"base",valid,gains)
    with (args.out/"fit.jsonl").open("x",buffering=1) as log:
        emit(log,kind="setup",training_positions=train["e"].shape[0]*train["e"].shape[1],
             validation_positions=valid["e"].shape[0]*valid["e"].shape[1],
             parameters=sum(p.numel() for p in net.parameters()),initial_validation=base,**provenance(args,"fit",cap))
        zero = net.packed()
        for arm in ARMS:
            net.load_state_dict(zero)
            if arm==ARMS[0] and args.resume_first:
                recovered = read(args.resume_first)
                if (recovered[0]["initial_validation"]!=base or
                    recovered[0]["hashes"][str(args.protocol)]!=digest(args.protocol) or
                    [r["epoch"] for r in recovered[1:]]!=[1,2,3] or
                    any(r["kind"]!="epoch" or r["arm"]!=arm or r["steps"]!=24 for r in recovered[1:])):
                    raise ValueError("Unexpected interrupted fit")
                path = args.out/(arm+".npz")
                scores = [base]+[r["validation"] for r in recovered[1:]]
                best_epoch = min(range(len(scores)),key=lambda i:scores[i]["kl"])
                record = dict(arm=arm,epoch=best_epoch,score=scores[best_epoch],file=path.name,sha=digest(path))
                restored = params(args,record)
                if validation(model,restored,arm,valid,gains)!=record["score"]:
                    raise ValueError("Archived checkpoint failed exact validation")
                for r in recovered[1:]:
                    emit(log,**r)
                emit(log,kind="selected",recovered=True,**record)
                del restored
                continue
            opt = torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01,foreach=False)
            best_epoch, best_score, best = 0, base, zero
            for epoch in range(3):
                order = np.random.default_rng(200100+epoch).permutation(len(fit_rows))
                losses = []
                for batch,start_idx in enumerate(range(0,len(order),4)):
                    ids = torch.tensor(order[start_idx:start_idx+4],device="musa")
                    offset = (epoch+batch)%4
                    pick = torch.arange(offset,train["e"].shape[1],4,device="musa")
                    emb = train["e"].index_select(0,ids)
                    h = train["h"].index_select(0,ids)
                    with torch.no_grad():
                        target = train["bf8"].index_select(0,ids).index_select(1,pick)
                        teacher = model.lm_head(target).float().log_softmax(-1)
                    z = trajectory(model,net,arm,h,emb,gains)
                    logits = model.lm_head(z.index_select(1,pick))
                    loss = kl(teacher,logits).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    if not torch.isfinite(norm) or not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite gradient or objective: {arm}/{epoch}/{batch}")
                    opt.step()
                    losses.append(float(loss.detach()))
                score = validation(model,net,arm,valid,gains)
                if score["kl"]<best_score["kl"]:
                    best_epoch, best_score, best = epoch+1, score, net.packed()
                emit(log,kind="epoch",arm=arm,epoch=epoch+1,train_kl=float(np.mean(losses)),steps=len(losses),
                     validation=score,peak_bytes=check_peak(36),elapsed=perf_counter()-start)
            net.load_state_dict(best)
            again = validation(model,net,arm,valid,gains)
            if again!=best_score:
                raise ValueError(f"Stored BF16 checkpoint changed validation: {again}, {best_score}")
            path = args.out/(arm+".npz")
            with path.open("xb") as f:
                np.savez_compressed(f,**{k:v.contiguous().view(torch.int16).numpy().view(np.uint16) for k,v in best.items()})
            emit(log,kind="selected",arm=arm,epoch=best_epoch,score=again,file=path.name,sha=digest(path))
            del opt
        sync("musa")
        emit(log,kind="complete",seconds=perf_counter()-start,peak_bytes=check_peak(36))


def params(args, record):
    path = args.out/record["file"]
    if digest(path)!=record["sha"]:
        raise ValueError("Selected parameters have changed")
    net = Transfer("musa")
    with np.load(path,allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[k].copy().view(np.int16)).view(torch.bfloat16) for k in f})
    return net


@torch.no_grad()
def audit_writes(model, net, e, h, gains, arm):
    # Replay each head on CPU with a mutable row bank fed only one word at a time.
    errors = []
    def audit(q,k,v,old,u,own,past,correction,y,depth,layer):
        head = (11*depth+layer)%q.shape[1]
        def extract(t):
            return t[0,head].detach().cpu().double()
        raw, prior = extract(v),extract(old)
        updates, private, history, diffs, actual = map(extract,(u,own,past,correction,y))
        delta = raw-prior
        gate_input = delta/(delta.square().mean(-1,keepdim=True)+1e-6).sqrt()
        w = net.weight[layer,head].bfloat16().cpu().double()
        b = net.bias[depth-2,layer,head].bfloat16().cpu().double()
        factor = (gate_input@w/DIM**.5+b).tanh()[:,None]
        message = factor*delta
        if arm=="edge_value":
            message = factor*raw*delta.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()/(raw.square().mean(-1,keepdim=True)+1e-6).sqrt()
        message[0].zero_()
        gate_error=float((message-updates).abs().max())
        current = []
        eq_error = 0.
        max_read, max_delta = 0.,0.
        keys, queries = extract(k),extract(q)
        for t in range(len(raw)):
            m = updates[t].float()
            if arm=="aligned_delta":
                current.append((raw[t].float()+m).bfloat16().double())
            else:
                if t:
                    current[-1]=(current[-1].float()+m).bfloat16().double()
                current.append((raw[t].float()-m).bfloat16().double())
            eq_error=max(eq_error,float((current[-1]-private[t]).abs().max()))
            if t:
                eq_error=max(eq_error,float((current[-2]-history[t-1]).abs().max()))
            prob=(keys[:t+1]@queries[t]/DIM**.5).softmax(0)
            exact=prob@torch.stack(current)
            scale=exact.norm().clamp_min(1e-9)
            max_delta=max(max_delta,float((prob@(torch.stack(current)-raw[:t+1])-diffs[t]).norm()/scale))
            max_read=max(max_read,float((exact-actual[t]).norm()/scale))
        errors.append((gate_error,eq_error,max_delta,max_read))
    z = trajectory(model,net,arm,h,e,gains,audit)
    logits = model.lm_head(z).float()
    alt_e, alt_h = e.clone(), h.clone()
    alt_e[:,5:].neg_()
    alt_h[:,5:].neg_()
    future = trajectory(model,net,arm,alt_h,alt_e,gains)
    future_effect = float((future[:,:5].float()-z[:,:5].float()).abs().max())
    if future_effect:
        raise ValueError(f"Changing only future input changed the prefix: {future_effect}")
    short = model.lm_head(trajectory(model,net,arm,h[:,:5],e[:,:5],gains)).float()
    original = model.lm_head(trajectory(model,net,"base",h,e,gains)).float()
    original_short = model.lm_head(trajectory(model,net,"base",h[:,:5],e[:,:5],gains)).float()
    serial, cache = stream(model,net,arm,h,e,gains)
    base_serial, base_cache = stream(model,net,"base",h,e,gains)
    result = np.max(errors,axis=0)
    if result[0]>.0002 or result[1]!=0 or result[2]>.0002 or result[3]>.02 or len(errors)!=3*LAYERS:
        raise ValueError(f"Independent stream update mismatch {arm}: {result}")
    if cache.bytes()!=base_cache.bytes() or cache.rewrites!=(0 if arm=="aligned_delta" else (e.shape[1]-1)*3*LAYERS):
        raise ValueError("The streaming route allocated more persistent history or missed a write")
    return dict(arm=arm,gate_abs=float(result[0]),stored_row_abs=float(result[1]),correction_rel=float(result[2]),
                output_rel=float(result[3]),true_stream_kl=float(kl(logits.log_softmax(-1),serial).mean()),
                true_stream_top_changes=int((logits.argmax(-1)!=serial.argmax(-1)).sum()),
                base_stream_kl=float(kl(original.log_softmax(-1),base_serial).mean()),
                base_stream_top_changes=int((original.argmax(-1)!=base_serial.argmax(-1)).sum()),
                truncated_prefix_kl=float(kl(logits[:,:5].log_softmax(-1),short).mean()),
                base_truncated_prefix_kl=float(kl(original[:,:5].log_softmax(-1),original_short).mean()),
                future_perturb_max=future_effect,prefix_positions=e.shape[1],persistent_bytes=cache.bytes(),updates=cache.rewrites)


@torch.no_grad()
def evaluate(args, model, cap, start):
    fitlog = read(args.out/"fit.jsonl")
    if fitlog[-1]["kind"]!="complete" or fitlog[0]["hashes"][str(args.protocol)]!=digest(args.protocol):
        raise ValueError("Incomplete training or changed protocol")
    chosen = {r["arm"]:r for r in fitlog if r["kind"]=="selected"}
    nets = {arm:params(args,chosen[arm]) for arm in ARMS}
    ref = np.load(args.reference,allow_pickle=False)
    if read(args.capture.parent/"eval.jsonl")[-1]["rows_sha"]!=digest(args.reference):
        raise ValueError("Shallow reference changed")
    src = {(d,int(i),int(p)):j for j,(d,i,p) in enumerate(zip(ref["domain"],ref["document"],ref["position"],strict=True))}
    rows = []
    with (args.out/"eval.jsonl").open("x",buffering=1) as log:
        emit(log,kind="setup",chosen={a:r["epoch"] for a,r in chosen.items()},**provenance(args,"evaluate",cap))
        for rec in cap[1:-1]:
            d,i,n=rec["domain"],rec["i"],rec["positions"]
            if d=="fit":
                continue
            record = data(model,rec,args.scratch)
            e,h=record["e"][None],record["h"][None]
            teacher = model.lm_head(record["bf8"]).float().log_softmax(-1)
            row = dict(domain=np.full(n,d),document=np.full(n,i),position=np.arange(n),
                       target=record["label"].cpu().numpy().astype(np.int32),teacher=teacher.argmax(-1).cpu().numpy().astype(np.int32))
            align = np.array([src[(d,i,p)] for p in range(n)])
            error = 0.
            for arm in ("base",*ARMS):
                net = nets[arm] if arm!="base" else nets["edge_delta"]
                z=trajectory(model,net,arm,h,e,cap[0]["gains"])
                metrics=selected_metrics(model.lm_head(z[0]).float(),teacher,record["label"])
                for k,v in metrics.items():
                    row[arm+"__"+k]=v
                    if arm=="base":
                        expected=ref["shallow_0__"+k][align]
                        if k=="top": np.testing.assert_array_equal(v,expected)
                        else: error=max(error,float(np.abs(v-expected).max()))
            if error>2e-5:
                raise ValueError("Shallow model differs from E196")
            if i==0 and d in ("wiki_test","pg19"):
                for a in ARMS:
                    emit(log,kind="audit",domain=d,source="selected",**audit_writes(model,nets[a],e[:,:9],h[:,:9],cap[0]["gains"],a))
                probe=Transfer("musa")
                probe.bias.fill_(.32)
                emit(log,kind="audit",domain=d,source="fixed_nonzero",**audit_writes(model,probe,e[:,:9],h[:,:9],cap[0]["gains"],"edge_delta"))
            rows.append(row)
            emit(log,kind="document",domain=d,i=i,token_sha=rec["token_sha"],seed=rec["seed"],positions=n,
                 reference_error=error,elapsed=perf_counter()-start,peak_bytes=check_peak(30))
        path=args.out/"positions.npz"
        with path.open("xb") as f:
            np.savez_compressed(f,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
        sync("musa")
        emit(log,kind="complete",positions=sum(len(r["target"]) for r in rows),rows_sha=digest(path),
             seconds=perf_counter()-start,peak_bytes=check_peak(30))


def main(args):
    start=perf_counter()
    cap=read(args.capture)
    if cap[0]["revision"]!=REV or cap[0]["merged_sha"]!=WEIGHTS or cap[-1]["positions"]!=12032:
        raise ValueError("Changed model or panel")
    args.out.mkdir(parents=True,exist_ok=True)
    with fixed_model(args) as model:
        (fit if args.stage=="fit" else evaluate)(args,model,cap,start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","evaluate"))
    for k in ("assets","checkpoint","capture","scratch","reference","protocol","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--resume-first",type=Path)
    main(p.parse_args())
