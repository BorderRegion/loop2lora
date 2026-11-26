"""Optimize only the current token, then transplant another context's learned control."""

import argparse
import json
from math import sqrt
from pathlib import Path
import random
import statistics
from time import perf_counter

import torch
from torch.nn import functional as F

from causal_control import Controller, REV, TRAIN_HASH, take, validation_rows
from control_site import drive
from huginn_runtime import load_model, step


def selected_positions(dev, length):
    rng = random.Random(62101)
    return [(i, rng.randrange(q*length//4, (q+1)*length//4)) for i in sorted(dev) for q in range(4)]


@torch.no_grad()
def find_donors(train, dev, queries, device):
    """Select only from train using token identity and the cosine of the visible first state."""
    tokens = torch.tensor([dev[i]["ids"][p].item() for i,p in queries],device=device)
    features = F.normalize(torch.stack([dev[i]["h1"][p] for i,p in queries]).to(device).float())
    same_scores, all_scores = [], []
    for start in range(0,len(train),8):
        chunk = train[start:start+8]
        h = torch.stack([r["h1"] for r in chunk]).to(device).flatten(0,1).float()
        ids = torch.stack([r["ids"][:-1] for r in chunk]).to(device).flatten()
        scores = features @ F.normalize(h).T
        same_scores.append(scores.masked_fill(tokens[:,None] != ids[None,:],-torch.inf).cpu())
        all_scores.append(scores.cpu())
    lexical = torch.cat(same_scores,dim=1)
    full = torch.cat(all_scores,dim=1)
    covered = lexical.isfinite().any(dim=1)
    scores = torch.where(covered[:,None],lexical,full)
    best, index = scores.max(dim=1)
    length = len(train[0]["h1"])
    return [(divmod(int(j),length),bool(c),float(s)) for j,c,s in zip(index,covered,best)]


class ContextBatch:
    def __init__(self,model,rows,sites,freq):
        self.model, self.freq = model, freq
        indices, positions = zip(*sites)
        self.pos = torch.tensor(positions,device=freq.device)
        self.batch = torch.arange(len(sites),device=freq.device)
        timeline = torch.arange(freq.shape[1],device=freq.device)
        self.scope = (self.pos[:,None] == timeline[None,:]).unsqueeze(-1)
        self.e, self.h1, self.h4, h8 = [take(rows,indices,k,freq.device) for k in ("e","h1","h4","h8")]
        self.labels = take(rows,indices,"ids",freq.device)[self.batch,self.pos+1]
        with torch.no_grad():
            self.ref = self.read(h8)
            self.probs = self.ref.exp()

    def read(self,h):
        # Only the requested position needs a vocabulary projection. Both Coda layers see the whole prefix.
        model = self.model
        h = model.transformer.ln_f(h)
        for idx,block in enumerate(model.transformer.coda,1):
            h = block(h,self.freq,torch.tensor(-idx),None,None)
        x = model.transformer.ln_f(h[self.batch,self.pos])
        return model.lm_head(x).float().log_softmax(-1)

    def response(self,control,e=None,h1=None):
        e = self.e if e is None else e
        h1 = self.h1 if h1 is None else h1
        perturbed = self.scope * control[:,None,:]
        return self.read(drive(self.model,"persistent",e,h1,self.h4,self.freq,perturbed))

    def kl(self,pred):
        return (self.probs*(self.ref-pred)).sum(-1)

    @torch.no_grad()
    def check(self,basis):
        zero = basis.new_zeros(len(self.pos),basis.shape[0])
        native = self.read(self.h4)
        same = self.response(zero)
        kl = ((native.exp()*(native-same)).sum(-1)).max().item()
        test_control = basis[:,0].expand(len(self.pos),-1)*.1
        base = self.response(test_control)
        e,h1 = self.e.clone(),self.h1.clone()
        for j,p in enumerate(self.pos.tolist()):
            e[j,p+1:] = e[j,p+1:].flip(0)
            h1[j,p+1:] = h1[j,p+1:].flip(0)
        err = (base-self.response(test_control,e,h1)).abs().max().item()
        if kl > .001 or err > .0001:
            raise RuntimeError(f"zero/suffix check failed: {kl}, {err}")
        return dict(zero_kl_max=kl,suffix_logprob_difference_max=err)

    def optimize(self,basis,steps):
        z = basis.new_zeros(len(self.pos),basis.shape[1],requires_grad=True)
        opt = torch.optim.Adam([z],lr=.035,foreach=False)
        best = torch.full((len(z),),torch.inf,device=z.device)
        selected = torch.zeros_like(z)
        for n in range(steps+1):
            kl = self.kl(self.response(z @ basis.T))
            with torch.no_grad():
                better = kl < best
                selected = torch.where(better[:,None],z,selected)
                best = torch.minimum(best,kl)
            if n < steps:
                opt.zero_grad(set_to_none=True)
                kl.mean().backward()
                opt.step()
        return selected.detach().cpu()


@torch.no_grad()
def score(batch,basis,oracle,donor,wrong,controller):
    h5 = step(batch.model,batch.h4,batch.e,batch.freq,5)
    h6 = step(batch.model,h5,batch.e,batch.freq,6)
    predictions = dict(native4=batch.read(batch.h4),native5=batch.read(h5),native6=batch.read(h6),teacher8=batch.ref)
    learned = controller(batch.e[batch.batch,batch.pos],batch.h1[batch.batch,batch.pos])
    predictions["learned_current"] = batch.response(learned)
    for arm,values in (("current_oracle",oracle),("training_donor",donor),("shuffled_donor",wrong)):
        predictions[arm] = batch.response(values.to(basis.device)@basis.T)
    rows = []
    for arm,pred in predictions.items():
        values = torch.stack((batch.kl(pred),-pred[batch.batch,batch.labels],
                              pred.argmax(-1).eq(batch.ref.argmax(-1)).float()),dim=1).tolist()
        rows.extend((j,dict(arm=arm,kl=x[0],nll=x[1],top1=x[2])) for j,x in enumerate(values))
    return rows


def main(args):
    torch.set_num_threads(8)
    started = perf_counter()
    args.outdir.mkdir(exist_ok=True,parents=True)
    model,_ = load_model(args.assets/"huginn",args.device)
    model.requires_grad_(False)
    panel = [json.loads(l) for l in args.panel.read_text().splitlines()]
    pack = torch.load(args.cache,map_location="cpu",weights_only=True)
    if pack["rev"] != REV or pack["manifest"] != json.loads((args.trained/"train_panel.json").read_text()):
        raise ValueError("training panel or model revision mismatch")
    if panel[-1]["kind"] != "complete":
        raise ValueError("validation panel incomplete")
    train = pack["rows"]
    length = panel[0]["length"]
    freq = model.freqs_cis.index_select(1,torch.arange(length,device=args.device))
    dev = validation_rows(model,args.scratch,panel,freq)
    queries = selected_positions(dev,length)
    donors = find_donors(train,dev,queries,freq.device)
    raw = torch.load(args.bases,map_location="cpu",weights_only=True)["persistent"]
    controller = Controller("persistent",raw,torch.ones(raw.shape[0]),torch.ones(raw.shape[0]))
    controller.load_state_dict(torch.load(args.trained/"persistent.pt",map_location="cpu",weights_only=True))
    controller = controller.to(freq.device).eval().requires_grad_(False)
    basis = raw.to(freq.device)*sqrt(raw.shape[0]/raw.shape[1])
    groups = range(0,len(queries),4)
    with (args.outdir/"transfer.jsonl").open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",model_revision=REV,train_sha256=TRAIN_HASH,seed=62101,steps=12,
              controls_per_token=basis.shape[1],positions=len(queries),batch=4,torch=str(torch.__version__))
        for (i,p),((di,dp),covered,cos) in zip(queries,donors):
            write(kind="match",i=i,position=p,token=int(dev[i]["ids"][p]),donor_i=di,
                  donor_position=dp,donor_token=int(train[di]["ids"][dp]),same_token=covered,cosine=cos)
        coefficients = {}
        for name,source,sites in (("donor",train,[r[0] for r in donors]),("oracle",dev,queries)):
            coeffs = []
            for start in groups:
                batch = ContextBatch(model,source,sites[start:start+4],freq)
                if start == 0:
                    write(kind="check",partition=name,**batch.check(basis))
                coeffs.append(batch.optimize(basis,12))
            coefficients[name] = torch.cat(coeffs)
            print(name,"completed",flush=True)
        torch.save(coefficients,args.outdir/"coordinates.pt")
        wrong = coefficients["donor"].roll(17,0)
        collected = {}
        for start in groups:
            sites = queries[start:start+4]
            batch = ContextBatch(model,dev,sites,freq)
            stop = start+len(sites)
            results = score(batch,basis,coefficients["oracle"][start:stop],coefficients["donor"][start:stop],
                            wrong[start:stop],controller)
            for j,r in results:
                i,p = sites[j]
                write(kind="position",i=i,position=p,**r)
                collected.setdefault((i,r["arm"]),[]).append(r)
        for (i,arm),rows in collected.items():
            write(kind="article",i=i,arm=arm,**{k:statistics.mean(r[k] for r in rows) for k in ("kl","nll","top1")})
        write(kind="complete",seconds=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","cache","bases","trained","outdir"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
