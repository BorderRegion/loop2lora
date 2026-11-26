"""Fold four middle recurrences with causal powers of a real anchor's attention routing."""

import argparse
import json
from math import sqrt
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from evaluate import metrics, read_row
from huginn_runtime import initial, load_model, step


def gather(model, args, ref, i, freq):
    saved = read_row(args.scratch, i)
    e = saved["e"][None].to(freq.device)
    h1 = step(model, initial(model, e, ref["seed"]+i), e, freq, 1)
    native = F.scaled_dot_product_attention
    heads = []
    count = 0

    def observe(q, k, v, *a, **kw):
        nonlocal count
        count += 1
        if count == len(model.transformer.core_block):
            logits = (q.float() @ k.float().transpose(-2,-1)) / sqrt(q.shape[-1])
            invalid = torch.ones(logits.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
            prob = logits.masked_fill(invalid, -torch.inf).softmax(-1)[0]
            if prob.masked_select(invalid).count_nonzero().item() != 0:
                raise ValueError("noncausal anchor")
            heads.extend(x.mean(0).cpu() for x in torch.tensor_split(prob, 4, dim=0))
            heads.append(prob.mean(0).cpu())
        return native(q,k,v,*a,**kw)

    with patch.object(F, "scaled_dot_product_attention", observe):
        h2 = step(model, h1, e, freq, 2)
    if not torch.equal(h2[0].cpu(), saved["h2"]) or len(heads) != 5:
        raise ValueError("anchor differs from original model")
    h = saved["h4"][None].to(freq.device)
    for t in (5, 6):
        h = step(model, h, e, freq, t)
    return dict(e=saved["e"], h1=h1[0].cpu(), h2=saved["h2"], h4=saved["h4"], h6=h[0].cpu(),
                h8=saved["h8"], ids=saved["ids"], heads=heads)


def streams(row):
    return row["h2"].float(), row["h2"].float()-row["h1"].float(), row["e"].float()


def direct_features(row):
    h, d, e = streams(row)
    return torch.stack((h, d, e, torch.ones_like(h)), dim=-1)


def base_term(row, fit):
    return (direct_features(row)*fit["base"]).sum(-1)


def feature_sets(row, fit):
    h = torch.cat(streams(row), dim=-1)
    s = ((h-fit["mean"])/fit["scale"]) @ fit["projection"]
    p = row["heads"][-1]
    ps = p @ s
    steps, uniform = [s, ps], [s]
    n = torch.arange(1, len(s)+1, dtype=s.dtype)[:,None]
    for j in range(4):
        uniform.append(uniform[-1].cumsum(dim=0)/n)
        if j < 3:
            steps.append(p @ steps[-1])
    static = [s]+[a @ s for a in row["heads"][:-1]]
    return {"local": s, "one": torch.cat((s,ps), dim=-1), "single_groups": torch.cat(static, dim=-1),
            "uniform": torch.cat(uniform, dim=-1), "multi": torch.cat(steps, dim=-1)}


def identify(rows):
    d = rows[0]["h2"].shape[-1]
    gram = torch.zeros(d,4,4)
    cross = torch.zeros(d,4,1)
    xs = []
    for row in rows:
        x = direct_features(row).transpose(0,1).contiguous()
        y = (row["h6"].float()-row["h2"].float()).T[:,:,None]
        gram.baddbmm_(x.transpose(1,2), x)
        cross.baddbmm_(x.transpose(1,2), y)
        xs.append(torch.cat(streams(row), dim=-1))
    regular = torch.diag_embed(.01*gram.diagonal(dim1=-2,dim2=-1).clamp_min(1e-5))
    fit = {"base": torch.linalg.solve(gram+regular, cross).squeeze(-1)}
    x = torch.cat(xs)
    fit["mean"], fit["scale"] = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x-fit["mean"])/fit["scale"]
    torch.manual_seed(418)
    _, _, v = torch.pca_lowrank(x, q=40, center=False, niter=3)
    fit["projection"] = v[:,:32].contiguous()
    target = torch.cat([r["h6"].float()-r["h2"].float()-base_term(r,fit) for r in rows])
    by_row = [feature_sets(r,fit) for r in rows]
    fit["readouts"] = {}
    for key in by_row[0]:
        f = torch.cat([z[key] for z in by_row])
        gram = f.T @ f
        gram.diagonal().add_(.02*gram.diagonal().clone().clamp_min(1e-5))
        fit["readouts"][key] = torch.linalg.solve(gram, f.T @ target)
    fit["oracle_basis"] = torch.linalg.qr(fit["readouts"]["multi"].T, mode="reduced").Q.contiguous()
    return fit


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    model, _ = load_model(args.assets / "huginn", args.device)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("incomplete panel")
    pos = torch.arange(panel[0]["length"],device=args.device)
    freq = model.freqs_cis.index_select(1,pos)
    train = [gather(model,args,panel[0],r["i"],freq) for r in panel if r.get("partition")=="calibration"]
    fit = identify(train)
    torch.save(fit,args.params)
    del train
    print("calibrated closed-form readouts", flush=True)
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup", width=32, full_calls=4, teacher_calls=8, anchors=[1,2,7,8], calibration=32)
        for i in [r["i"] for r in panel if r.get("partition")=="evaluation"]:
            row = gather(model,args,panel[0],i,freq)
            e = row["e"][None].to(pos.device)
            labels = row["ids"][1:].to(pos.device)
            def logp(state):
                return model.predict_from_latents(state,position_ids=pos).logits.log_softmax(-1)
            teacher = logp(row["h8"][None].to(e))
            for t in (4,6):
                write(kind="article",i=i,arm=f"native{t}",**metrics(logp(row[f"h{t}"][None].to(e)),teacher,labels))
            x = feature_sets(row,fit)
            base = row["h2"].float()+base_term(row,fit)
            pred = {mode: base + v @ fit["readouts"][mode] for mode,v in x.items()}
            basis = fit["oracle_basis"]
            pred["base"] = base
            pred["oracle"] = base + ((row["h6"].float()-base) @ basis) @ basis.T
            for mode, state in pred.items():
                h = state[None].to(e)
                for t in (7,8):
                    h = step(model,h,e,freq,t)
                write(kind="article",i=i,arm=mode,**metrics(logp(h),teacher,labels))
        write(kind="complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("assets","scratch","panel","params","output"):
        p.add_argument(n,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
