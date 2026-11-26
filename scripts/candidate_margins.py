"""Measure depth and precision flips and distill candidate log-odds at a shared rank."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn

from causal_control import REV, TRAIN_HASH
from evaluate import metrics
from gate_curvature import ordered_candidates
from huginn_runtime import article_panel, initial, load_model, step, sync
from return_head import coda
from unscaled_switch import DirectSwitch
from weight_span import GROUP, normal_codebook


K, RANK, TRAIN_DOCS = 8, 16, 128
LOSSES = ("hidden", "distill", "margin")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def center(x):
    return x-x.mean(-1,keepdim=True)


def shortlist(scores):
    _,tokens = ordered_candidates(scores)
    return tokens[:,:K].contiguous()


def substitute(base,candidates,scores):
    mass = base.gather(1,candidates).logsumexp(-1,keepdim=True)
    return base.scatter(1,candidates,mass+scores.log_softmax(-1))


def stable_rank(scores,ids,vocab):
    target = scores.gather(1,ids[:,None])
    return 1+(scores>target).sum(-1)+((scores==target)&(vocab<ids[:,None])).sum(-1)


def check():
    s = torch.tensor([[0.,2.,2.,-.5],[2.,2.,1.,0.]])
    if stable_rank(s,torch.tensor([2,0]),torch.arange(4)).tolist()!=[2,1]:
        raise ValueError("tie rank differs")
    ids = torch.tensor([[1,2],[0,1]])
    p = s.log_softmax(-1)
    z = substitute(p,ids,torch.tensor([[0.,1.],[1.,0.]]))
    if (z.exp().sum(1)-1).abs().max()>1e-6 or not torch.equal(z[:,3],p[:,3]):
        raise ValueError("outside mass changed")
    v = torch.tensor([[2.,3.,-4.,1.]])
    if not torch.allclose(center(v).square().mean(),(v[:,:,None]-v[:,None,:]).square().mean()/2):
        raise ValueError("pairwise objective differs")


class FourBit:
    def __init__(self,model):
        self.weights = []
        for block in model.transformer.core_block:
            for module in (block.attn.Wqkv,block.attn.proj,block.mlp.fc,block.mlp.proj):
                if module.bias is not None:
                    raise ValueError("unexpected biased core matrix")
                weights = DirectSwitch(module,0,{4:normal_codebook(4)}).banks[4]
                self.weights.append((module,nn.Parameter(weights,requires_grad=False)))

    def apply(self):
        stack = ExitStack()
        for module,weight in self.weights:
            stack.enter_context(patch.object(module,"weight",weight))
        return stack


def readout(model,h,freq):
    field = []
    def capture(module,args):
        field.append(args[0].flatten(0,1))
    with model.lm_head.register_forward_pre_hook(capture):
        scores = coda(model,h,freq).flatten(0,1)
    return field[0],scores


def passes(model,e,h,freq,depths):
    outputs = {}
    for t in range(1,max(depths)+1):
        h = step(model,h,e,freq,t)
        if t in depths:
            outputs[t] = readout(model,h,freq)
    return outputs


def fine_scores(model,x,ids):
    return (model.lm_head.weight[ids].float()*x.float()[:,None]).sum(-1)


@torch.no_grad()
def calibration(args,model,quant):
    bank = torch.load(args.cache,map_location="cpu",weights_only=True)
    if bank["rev"]!=REV or bank["manifest"]!=json.loads(args.manifest.read_text()):
        raise ValueError("different training trajectories")
    rows = bank["rows"][:TRAIN_DOCS]
    held = {}
    for offset in range(0,len(rows),4):
        group = rows[offset:offset+4]
        e,y = [torch.stack([r[key] for r in group]).to(args.device) for key in ("e","h8")]
        for j,r in enumerate(group):
            actual = hashlib.sha256(r["ids"].numpy().astype("<i8").tobytes()).hexdigest()
            if actual!=bank["manifest"][offset+j]["sha256"]:
                raise ValueError("different training token window")
        h0 = torch.cat([initial(model,e[j:j+1],206200+offset+j) for j in range(len(group))])
        freq = model.freqs_cis[:,:e.shape[1]]
        target,target_logits = readout(model,y,freq)
        with quant.apply():
            out = passes(model,e,h0,freq,(3,4))
        x,base = out[4]
        ids = shortlist(base)
        fields = dict(x=x,y=target,ids=ids,precise=fine_scores(model,x,ids),
                      target=target_logits.gather(1,ids),trend=(base-out[3][1]).gather(1,ids))
        for key,value in fields.items():
            held.setdefault(key,[]).append(value.detach())
    return {key:torch.cat(values) for key,values in held.items()}


def fit(model,data,emit):
    x = data["x"]
    torch.manual_seed(114026)
    base = nn.Sequential(nn.Linear(x.shape[1],RANK,bias=False),nn.Linear(RANK,x.shape[1],bias=False))
    nn.init.zeros_(base[1].weight)
    heads = {name:deepcopy(base).to(x.device) for name in LOSSES}
    opts = {k:torch.optim.AdamW(v.parameters(),lr=.002,weight_decay=.01,foreach=False) for k,v in heads.items()}
    trend = center(data["trend"])
    alpha = float((center(data["target"]-data["precise"])*trend).sum()/trend.square().sum())
    for epoch in range(4):
        gen = torch.Generator().manual_seed(114100+epoch)
        losses = {k:torch.zeros((),device=x.device) for k in heads}
        for at in torch.randperm(len(x),generator=gen).to(x.device).split(256):
            v = x[at].float()
            teacher = data["target"][at]
            weight = model.lm_head.weight[data["ids"][at]].float()
            for name,head in heads.items():
                delta = head(v)
                if name=="hidden":
                    loss = (v+delta-data["y"][at].float()).square().mean()
                else:
                    scores = data["precise"][at]+(weight@delta.unsqueeze(-1)).squeeze(-1)
                    if name=="margin":
                        loss = center(scores-teacher).square().mean()
                    else:
                        loss = -(teacher.softmax(-1)*scores.log_softmax(-1)).sum(-1).mean()
                opts[name].zero_grad(set_to_none=True)
                loss.backward()
                opts[name].step()
                losses[name] += loss.detach()*len(at)
        emit(kind="fit",epoch=epoch+1,losses={k:float(v/len(x)) for k,v in losses.items()})
    return heads,alpha


def documents(args,tok):
    test = args.assets/"test.parquet"
    for i,(meta,ids) in enumerate(article_panel(test,tok,96,16,62201)):
        yield "wiki_test",i,meta,ids
    for i,rec in enumerate(json.loads(args.books.read_text())["records"]):
        yield "pg19",i,{k:v for k,v in rec.items() if k!="tokens"},torch.tensor(rec["tokens"][:257])


@torch.no_grad()
def score_document(model,quant,heads,alpha,e,h0,freq,labels,report,control):
    bf = passes(model,e,h0,freq,(4,5,6,8))
    with quant.apply():
        q = passes(model,e,h0,freq,(3,4,5,8))
    teacher = bf[8][1].log_softmax(-1)
    top = teacher.argmax(-1)
    vocab = torch.arange(teacher.shape[1],device=teacher.device)
    def score(arm,lp):
        m = metrics(lp[None],teacher[None],labels)
        report(kind="arm",arm=arm,**m,chosen=lp.argmax(-1).tolist())
        return m
    for t,(_,logits) in bf.items():
        m = score(f"bf{t}",logits.log_softmax(-1))
        if any(abs(m[k]-control[f"native{t}"][k])>1e-5 for k in ("kl","top1","nll")):
            raise ValueError("different BF16 E022 control")
    for t in (4,5,8):
        score(f"q{t}",q[t][1].log_softmax(-1))
    x,logits = q[4]
    ids = shortlist(logits)
    base = logits.log_softmax(-1)
    exact = fine_scores(model,x,ids)
    score("fp32_read8",substitute(base,ids,exact))
    trend = (logits-q[3][1]).gather(1,ids)
    score("contrast8",substitute(base,ids,exact+alpha*trend))
    for name,head in heads.items():
        updated = x.float()+head(x.float())
        score(name+"_8",substitute(base,ids,fine_scores(model,updated,ids)))
        full = model.lm_head(updated.to(x.dtype)).float().log_softmax(-1)
        score(name+"_full",full)
    pair = ids[:,:2]
    def gap(values):
        v = values.gather(1,pair)
        return (v[:,0]-v[:,1]).tolist()
    for name,s in (("bf4",bf[4][1]),("q4",logits)):
        values = s.topk(2,-1).values
        report(kind="geometry",source=name,rank=stable_rank(s,top,vocab).tolist(),
               margin=(values[:,0]-values[:,1]).tolist())
    report(kind="pair",a=pair[:,0].tolist(),b=pair[:,1].tolist(),q4=gap(logits),bf4=gap(bf[4][1]),
           q8=gap(q[8][1]),bf8=gap(bf[8][1]),precise=(exact[:,0]-exact[:,1]).tolist())


def main(args):
    check()
    if args.check:
        print("ties, candidate mass and pairwise differences verified")
        return
    torch.set_num_threads(8)
    start = perf_counter()
    old = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if (old[-1]["kind"]!="complete" or old[0]["model_revision"]!=REV or
        fingerprint(args.assets/"test.parquet")!=old[0]["wiki_sha256"] or
        fingerprint(args.books)!=old[0]["book_panel_sha256"] or
        fingerprint(args.manifest)!="eab214c7d8e231ae7d76cac6cccb9146c6af68bedd33346d18e288ee7ef6662a"):
        raise ValueError("different calibration or evaluation panel")
    docs = {(r["corpus"],r["i"]):r for r in old if r["kind"]=="document"}
    controls = {(r["corpus"],r["i"],r["arm"]):r for r in old if r["kind"]=="article"}
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"margins.jsonl").open("x",buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row,allow_nan=False)+"\n")
        model,tok = load_model(args.assets/"huginn",args.device)
        model.requires_grad_(False)
        import transformers
        emit(kind="setup",revision=REV,torch=str(torch.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name(),training_sha256=TRAIN_HASH,manifest_sha256=fingerprint(args.manifest),
             eval_reference_sha256=fingerprint(args.reference),group=GROUP,bits=4,docs=TRAIN_DOCS,rank=RANK,
             k=K,lr=.002,epochs=4,primary="margin_full",wiki_revision="b08601e04326c79dfdd32d625aee71d232d685c3",
             wiki_test_sha256=old[0]["wiki_sha256"],pg19_panel_sha256=old[0]["book_panel_sha256"])
        with torch.no_grad():
            quant = FourBit(model)
        data = calibration(args,model,quant)
        emit(kind="calibration",positions=len(data["x"]),elapsed_s=perf_counter()-start)
        heads,alpha = fit(model,data,emit)
        del data
        weights = args.output/"heads.pt"
        torch.save({k:{n:p.cpu() for n,p in v.state_dict().items()} for k,v in heads.items()},weights)
        emit(kind="heads",alpha=alpha,parameters=sum(v.numel() for v in heads["margin"].parameters()),
             sha256=fingerprint(weights),elapsed_s=perf_counter()-start)
        for corpus,i,meta,cpu in documents(args,tok):
            doc = docs[corpus,i]
            if meta!=doc["metadata"] or len(cpu)-1!=doc["length"]:
                raise ValueError("different document")
            def report(**r):
                emit(corpus=corpus,i=i,**r)
            ids = cpu.to(args.device)
            pos = torch.arange(len(cpu)-1,device=args.device)
            with torch.no_grad():
                e,_ = model.embed_inputs(ids[None,:-1],position_ids=pos)
                h0 = initial(model,e,doc["seed"])
                report(kind="document",seed=doc["seed"],meta=meta,labels=cpu[1:].tolist(),
                       token_sha256=hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest())
                score_document(model,quant,heads,alpha,e,h0,model.freqs_cis.index_select(1,pos),ids[1:],report,
                               {f"native{t}":controls[corpus,i,f"native{t}"] for t in (4,5,6,8)})
            if i==0:
                print(corpus,"first audited",round(perf_counter()-start,1),flush=True)
        sync(args.device)
        emit(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","cache","manifest","books","reference","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
