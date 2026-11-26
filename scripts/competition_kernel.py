"""Fit signed candidate score changes with matched linear and Gaussian landmark features."""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import normalize

from candidate_margins import (FourBit, K, calibration, center, documents, fine_scores, fingerprint,
                              passes, shortlist, substitute)
from causal_control import REV
from evaluate import metrics
from huginn_runtime import initial, load_model, sync


WIDTH = 64


def design(raw,kind,band):
    return raw if kind=="linear" else ((raw-1)/band).exp()


class Features:
    def __init__(self,cosines,kind,observed=None):
        values = cosines if observed is None else cosines[observed]
        distance = 1-values.topk(8,dim=-1).values[:,-1]
        self.band = float(distance.median().clamp_min(1e-5))
        self.kind = kind
        f = design(values,kind,self.band)
        self.mean = f.mean(0)
        self.scale = f.std(0,unbiased=False).clamp_min(1e-6)*sqrt(f.shape[1])

    def __call__(self,cosines):
        return (design(cosines,self.kind,self.band)-self.mean)/self.scale

    def state(self):
        return {"kind":self.kind,"band":self.band,"mean":self.mean.cpu(),"scale":self.scale.cpu()}


def with_intercept(x):
    return torch.cat((x,torch.ones_like(x[:,:1])),1)


def apply_design(c,g,t):
    return (g@(c@t).unsqueeze(-1)).squeeze(-1)


def adjoint(c,g,y):
    return c.T@(g.transpose(-1,-2)@y.unsqueeze(-1)).squeeze(-1)


def ridge(c,g,y):
    diag = c.square().T@g.square().sum(1)
    pen = diag.mean()
    regularizer = float(pen)
    def normal(t):
        return adjoint(c,g,apply_design(c,g,t))+pen*t
    rhs = adjoint(c,g,y)
    scale = rhs.norm().clamp_min(1e-12)
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = r/(diag+pen)
    p = z.clone()
    prod = (r*z).sum()
    it = 0
    for it in range(1,129):
        ap = normal(p)
        step_size = prod/(p*ap).sum()
        x += step_size*p
        r -= step_size*ap
        if it%4==0 and float(r.norm()/scale)<2e-4:
            break
        z = r/(diag+pen)
        next_prod = (r*z).sum()
        p = z+(next_prod/prod)*p
        prod = next_prod
    residual = float((normal(x)-rhs).norm()/scale)
    if not residual<.002:
        raise ValueError(f"ridge solution residual {residual:g}")
    error = float((apply_design(c,g,x)-y).square().mean())
    return x,dict(iters=it,penalty=regularizer,normal_relative_residual=residual,train_margin_mse=error)


def check():
    gen = torch.Generator().manual_seed(115027)
    c = torch.randn(30,5,generator=gen,dtype=torch.float64)
    g = torch.randn(30,4,3,generator=gen,dtype=torch.float64)
    y = torch.randn(30,4,generator=gen,dtype=torch.float64)
    matrix = (c[:,None,:,None]*g[:,:,None,:]).reshape(120,15)
    gram = matrix.T@matrix
    actual,info = ridge(c,g,y)
    ref = torch.linalg.solve(gram+torch.eye(15,dtype=gram.dtype)*gram.diagonal().mean(),matrix.T@y.flatten())
    if ((actual.flatten()-ref).norm()/ref.norm()>.001 or
        abs(info["penalty"]-float(gram.diagonal().mean()))>1e-8):
        raise ValueError("operator fails explicit pairwise ridge comparison")


def unexplained(linear,radial):
    cov = (linear.T@linear).cpu().double()
    cross = (linear.T@radial).cpu().double()
    fit = (torch.linalg.pinv(cov,hermitian=True,rtol=1e-8)@cross).float().to(linear.device)
    return float((radial-linear@fit).square().sum()/radial.square().sum())


class Readout:
    def __init__(self,model,data,emit):
        gen = torch.Generator().manual_seed(115027)
        n,d = data["x"].shape
        if n!=128*96:
            raise ValueError("different calibration size")
        at = torch.arange(WIDTH)*192+torch.randint(0,96,(WIDTH,),generator=gen)
        self.anchors = normalize(data["x"][at.to(data["x"].device)].float())
        weights = model.lm_head.weight
        count = torch.bincount(data["ids"].flatten().cpu(),minlength=len(weights)).double()
        self.tokens = torch.multinomial(count,WIDTH,replacement=False,generator=gen)
        tok_anchors = normalize(weights[self.tokens.to(weights.device)].float())
        tc = torch.cat([normalize(w.float())@tok_anchors.T for w in weights.split(2048)])
        context = normalize(data["x"].float())@self.anchors.T
        ids = data["ids"]
        desired = center(data["target"]-data["precise"])
        self.methods = {}
        fits = {}
        sample = {}
        for kind in ("linear","rbf"):
            cf = Features(context,kind)
            tf = Features(tc,kind,ids.flatten())
            table = tf(tc)
            c = with_intercept(cf(context))
            g = table[ids]
            sample[kind] = (c[:,:-1],g.flatten(0,1))
            g = g-g.mean(1,keepdim=True)
            for static in (True,False):
                key = "static_"+kind if static else kind
                inp = c[:,-1:].contiguous() if static else c
                t,stats = ridge(inp,g,desired)
                fits[key] = dict(**stats,context_band=cf.band,token_band=tf.band)
                self.methods[key] = (cf,tf,table,t,static)
        emit(kind="fit",centers=at.tolist(),token_anchors=self.tokens.tolist(),loss0=float(desired.square().mean()),
             methods=fits,nonlinear_fraction_context=unexplained(sample["linear"][0],sample["rbf"][0]),
             nonlinear_fraction_tokens=unexplained(sample["linear"][1],sample["rbf"][1]),
             vocab=len(weights),width=d)

    def save(self,path):
        methods = {k:dict(context=cf.state(),token=tf.state(),coeff=t.cpu(),static=static)
                   for k,(cf,tf,_,t,static) in self.methods.items()}
        torch.save(dict(anchors=self.anchors.cpu(),token_ids=self.tokens,methods=methods),path)

    def corrections(self,x,ids):
        cos = normalize(x.float())@self.anchors.T
        for key,(cf,_,table,t,static) in self.methods.items():
            c = with_intercept(cf(cos))
            query = (c[:,-1:] if static else c)@t
            local = (table[ids]@query.unsqueeze(-1)).squeeze(-1)
            yield key,local,query@table.T


@torch.no_grad()
def run(args):
    check()
    if args.check:
        print("landmark ridge matches independent dense solution")
        return
    torch.set_num_threads(8)
    start = perf_counter()
    ref = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if (ref[-1]["kind"]!="complete" or ref[0]["revision"]!=REV or
        fingerprint(args.manifest)!=ref[0]["manifest_sha256"] or
        fingerprint(args.assets/"test.parquet")!=ref[0]["wiki_test_sha256"] or
        fingerprint(args.books)!=ref[0]["pg19_panel_sha256"]):
        raise ValueError("different E114 panel")
    docs = {(r["corpus"],r["i"]):r for r in ref if r["kind"]=="document"}
    old = {(r["corpus"],r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"kernel.jsonl").open("x",buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r,allow_nan=False)+"\n")
        model,tok = load_model(args.assets/"huginn",args.device)
        model.requires_grad_(False)
        emit(kind="setup",e114=ref[0],reference_sha256=fingerprint(args.reference),width=WIDTH,
             seed=115027,k=K,primary="rbf_8",device=torch.musa.get_device_name(),torch=str(torch.__version__))
        quant = FourBit(model)
        data = calibration(args,model,quant)
        predictor = Readout(model,data,emit)
        del data
        weights = args.output/"kernel.pt"
        predictor.save(weights)
        emit(kind="weights",sha256=fingerprint(weights),elapsed_s=perf_counter()-start)
        for corpus,i,meta,cpu in documents(args,tok):
            doc = docs[corpus,i]
            digest = hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest()
            if meta!=doc["meta"] or doc["token_sha256"]!=digest:
                raise ValueError("different evaluation window")
            ids = cpu.to(args.device)
            at = torch.arange(len(cpu)-1,device=args.device)
            freq = model.freqs_cis.index_select(1,at)
            e,_ = model.embed_inputs(ids[None,:-1],position_ids=at)
            h0 = initial(model,e,doc["seed"])
            teacher = passes(model,e,h0,freq,(8,))[8][1].log_softmax(-1)
            with quant.apply():
                x,logits = passes(model,e,h0,freq,(4,))[4]
            base = logits.log_softmax(-1)
            for arm,lp in (("q4",base),("bf8",teacher)):
                reference = old[corpus,i,arm]
                qa = metrics(lp[None],teacher[None],ids[1:])
                if (lp.argmax(-1).tolist()!=reference["chosen"] or
                    any(abs(qa[k]-reference[k])>1e-5 for k in ("kl","nll","top1"))):
                    raise ValueError("different teacher or shallow base")
            emit(kind="document",corpus=corpus,i=i,token_sha256=digest,seed=doc["seed"],native_checked=True)
            hot = shortlist(logits)
            fine = fine_scores(model,x,hot)
            for key,local,full in predictor.corrections(x,hot):
                for suffix,lp in (("_8",substitute(base,hot,fine+local)),("_full",(logits+full).log_softmax(-1))):
                    m = metrics(lp[None],teacher[None],ids[1:])
                    emit(kind="arm",corpus=corpus,i=i,arm=key+suffix,**m,chosen=lp.argmax(-1).tolist())
            if i==0:
                print(corpus,"first audited",round(perf_counter()-start,1),flush=True)
        sync(args.device)
        emit(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","cache","manifest","books","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    run(p.parse_args())
