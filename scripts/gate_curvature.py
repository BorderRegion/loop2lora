"""Predict a later greedy decision from actual shallow gate secants and nonlinear curvature."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from causal_control import REV, TRAIN_HASH, validation_rows
from evaluate import metrics
from huginn_runtime import load_model, step
from return_head import coda


K = 32
BASE = 6
TRAJECTORY = 4
FIRST = 32
SECOND = 16
ARMS = ("score", "trajectory", "first", "curvature", "combined")


class GateTrace:
    def __init__(self, model, stack):
        self.stage = 0
        self.records = {}
        self.layers = [b.mlp for b in model.transformer.core_block]
        for layer_idx, layer in enumerate(self.layers):
            for role, module in (("up", layer.fc), ("down", layer.proj)):
                hook = module.register_forward_hook(self.hook(layer_idx, role))
                stack.callback(hook.remove)

    def hook(self, layer_idx, role):
        def capture(module, inputs, output):
            if self.stage in (3, 4):
                rec = self.records.setdefault((self.stage, layer_idx), {})
                rec[role] = output
                if role == "up":
                    rec["input"] = inputs[0]
        return capture

    def observables(self, check):
        levels, first, second, errors = [], [], [], []
        self.stage = 0
        for idx, layer in enumerate(self.layers):
            old, new = self.records[3,idx], self.records[4,idx]
            g3,u3 = old["up"].float().chunk(2, dim=-1)
            g4,u4 = new["up"].float().chunk(2, dim=-1)
            f3,f4 = old["down"],new["down"]
            a3 = F.silu(g3)*u3
            a4 = F.silu(g4)*u4
            ahead = F.silu(2*g4-g3)*(2*u4-u3)
            curve = layer.proj((ahead-2*a4+a3).to(f4.dtype))
            levels.append(f4[0])
            first.append((f4-f3)[0])
            second.append(curve[0])
            if check:
                extrapolated = (2*new["input"].float()-old["input"].float()).to(f4.dtype)
                direct = layer(extrapolated).float()-2*f4.float()+f3.float()
                errors.append(float((direct-curve.float()).norm()/direct.norm().clamp_min(1e-7)))
        self.records.clear()
        return levels+first+second,errors


def grouped_readout(model, candidates, observables):
    length, k = candidates.shape
    dim = observables[0].shape[-1]//4
    weights = model.lm_head.weight[candidates].view(length,k,4,dim).transpose(1,2)
    values = torch.stack(observables,dim=1).reshape(length,len(observables),4,dim)
    groups = weights @ values.permute(0,2,3,1)
    return groups.permute(0,2,3,1).flatten(2).float()


def ordered_candidates(q):
    # BF16 produces frequent ties. Match full-vocabulary argmax, including the top-K boundary.
    cutoff = q.topk(K,dim=-1).values[:,-1:]
    greater, tied = q > cutoff, q == cutoff
    needed = K-greater.sum(-1,keepdim=True)
    keep = greater | (tied & (tied.cumsum(-1,dtype=torch.int32) <= needed))
    ids = keep.nonzero(as_tuple=True)[1].reshape(len(q),K)
    values = q.gather(1,ids)
    order = torch.argsort(values,dim=-1,descending=True,stable=True)
    return values.gather(1,order),ids.gather(1,order)


@torch.no_grad()
def extract(model, row, freq, trace, evaluation, check):
    e,h1,h4,h8 = [row[k][None].to(freq.device) for k in ("e","h1","h4","h8")]
    states = {1:h1}
    for depth in (2,3,4):
        trace.stage = depth
        states[depth] = step(model,states[depth-1],e,freq,depth)
    trace.stage = 0
    same = bool(torch.equal(states[4],h4)) if check else None
    obs,errors = trace.observables(check)
    if check and (not same or max(errors) > .06):
        raise RuntimeError(f"native state or independent FFN check failed: {same}, {errors}")
    q = coda(model,h4,freq)[0].log_softmax(-1)
    ref = coda(model,h8,freq)[0].log_softmax(-1)
    base,ids = ordered_candidates(q)
    if not torch.equal(ids[:,0],q.argmax(-1)):
        raise ValueError("candidate ordering disagrees with native argmax")
    ref_s = ref.gather(1,ids)
    target = ref.argmax(-1)
    labels = row["ids"][1:].to(freq.device)
    rank = torch.arange(K,device=freq.device).expand_as(base).float()/K
    def broadcast(x):
        return x.expand_as(base)
    p = q.exp()
    features = [base,base-base[:,:1],rank,broadcast(base[:,:1]-base[:,1:2]),
                broadcast(base.logsumexp(-1,keepdim=True)),broadcast(-(p*q).sum(-1,keepdim=True))]
    early = [coda(model,states[d],freq)[0].log_softmax(-1).gather(1,ids) for d in (2,3)]
    features.extend([*early,early[1]-early[0],base-early[1]])
    x = torch.cat((torch.stack(features,dim=-1),grouped_readout(model,ids,obs)),dim=-1)
    result = {k:v.cpu() for k,v in dict(x=x,base=base,ids=ids,ref_s=ref_s,teacher=target,labels=labels).items()}
    if evaluation:
        result["native"] = {}
        h = h4
        for d in (4,5,6,8):
            if d in (5,6):
                h = step(model,h,e,freq,d)
            pred = q if d == 4 else (ref if d == 8 else coda(model,h,freq)[0].log_softmax(-1))
            result["native"][f"native{d}"] = (metrics(pred[None],ref[None],labels),pred.argmax(-1).cpu())
        result["kl4"] = (ref.exp()*(ref-q)).sum(-1).cpu()
        result["nll4"] = (-q.gather(1,labels[:,None]).flatten()).cpu()
    return result,errors


class Ranker(nn.Module):
    def __init__(self, arm, center, scale):
        super().__init__()
        mask = torch.zeros_like(center)
        mask[:BASE] = 1
        offset = BASE+TRAJECTORY
        if arm in ("trajectory","combined"):
            mask[BASE:offset] = 1
        if arm in ("first","curvature","combined"):
            mask[offset:offset+FIRST] = 1
        if arm in ("curvature","combined"):
            mask[offset+FIRST:] = 1
        self.register_buffer("center",center)
        self.register_buffer("inverse_scale",mask/scale)
        self.net = nn.Sequential(nn.Linear(len(center),48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, base):
        x = ((x-self.center)*self.inverse_scale).clamp(-12,12)
        return base+self.net(x).squeeze(-1)


def train_head(arm, fit, write):
    x,base,target,center,scale = fit
    torch.manual_seed(62309)
    head = Ranker(arm,center,scale).to(x.device)
    opt = torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01,foreach=False)
    for epoch in range(6):
        gen = torch.Generator().manual_seed(62310+epoch)
        order = torch.randperm(len(x),generator=gen).to(x.device)
        accumulated = x.new_zeros(())
        for group in order.split(256):
            score = head(x[group],base[group])
            loss = -(target[group]*score.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            accumulated += loss.detach()*len(group)
        write(kind="fit",arm=arm,epoch=epoch+1,loss=accumulated.item()/len(x))
    return head.eval()


@torch.no_grad()
def score_head(head,row,device):
    base,ids,ref_s,teacher,labels,kl4,nll4 = [row[k].to(device) for k in
        ("base","ids","ref_s","teacher","labels","kl4","nll4")]
    score = head(row["x"].to(device),base)
    updated = score.log_softmax(-1)+base.logsumexp(-1,keepdim=True)
    delta = updated-base
    chosen = ids.gather(1,score.argmax(-1,keepdim=True)).squeeze(1)
    return dict(kl=float((kl4-(ref_s.exp()*delta).sum(-1)).mean()),
                nll=float((nll4-(delta*(ids==labels[:,None])).sum(-1)).mean()),
                top1=float(chosen.eq(teacher).float().mean())),chosen.cpu()


def record(write,i,arm,stats,chosen,row):
    teacher = row["teacher"]
    native_choice = row["native"]["native4"][1]
    before = native_choice.eq(teacher)
    after = chosen.eq(teacher)
    write(kind="article",i=i,arm=arm,**stats,corrected=int((~before & after).sum()),
          broken=int((before & ~after).sum()),changed=int(chosen.ne(native_choice).sum()),
          choices=chosen.tolist(),positions=len(teacher))


def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    args.outdir.mkdir(parents=True,exist_ok=True)
    model,_ = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    pack = torch.load(args.cache,map_location="cpu",weights_only=True)
    if (pack["rev"] != REV or pack["manifest"] != json.loads(args.manifest.read_text())
        or panel[-1]["kind"] != "complete"):
        raise ValueError("panel or checkpoint mismatch")
    dev = validation_rows(model,args.scratch,panel,model.freqs_cis[:,:panel[0]["length"]])
    freq = model.freqs_cis[:,:panel[0]["length"]]
    with (args.outdir/"ranking.jsonl").open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,train_sha256=TRAIN_HASH,calibration=len(pack["rows"]),
              eval_docs=len(dev),topk=K,groups=4,epochs=6,train_seed=62309,torch=str(torch.__version__))
        train,validation = [],{}
        with ExitStack() as stack:
            trace = GateTrace(model,stack)
            for split, data in (("train",enumerate(pack["rows"])),("dev",dev.items())):
                for j,(i,row) in enumerate(data):
                    result, errs = extract(model,row,freq,trace,split=="dev",j==0)
                    if j == 0:
                        write(kind="check",partition=split,native_equal=True,rel_curvature_rms=errs)
                    if split == "train":
                        train.append(result)
                    else:
                        validation[i] = result
                        write(kind="targets",i=i,teacher=result["teacher"].tolist(),labels=result["labels"].tolist())
                        for arm,(vals,chosen) in result["native"].items():
                            record(write,i,arm,vals,chosen,result)
                print("extracted",split,flush=True)
        tensors = {k:torch.cat([r[k] for r in train]).to(args.device) for k in ("x","base","ids","ref_s","teacher")}
        del train,pack
        x = tensors["x"]
        hard = tensors["ids"].eq(tensors["teacher"][:,None]).float()
        soft = tensors["ref_s"].softmax(-1)
        target = torch.where(hard.any(-1,keepdim=True),.5*(soft+hard),soft)
        fit = (x,tensors["base"],target,x.mean((0,1)),x.std((0,1)).clamp_min(1e-6))
        if x.shape[-1] != BASE+TRAJECTORY+FIRST+SECOND:
            raise ValueError("unexpected evidence dimension")
        for arm in ARMS:
            head = train_head(arm,fit,write)
            for i,row in validation.items():
                vals,chosen = score_head(head,row,args.device)
                record(write,i,arm,vals,chosen,row)
            torch.save(head.cpu().state_dict(),args.outdir/(arm+".pt"))
            print("scored",arm,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","cache","manifest","outdir"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
