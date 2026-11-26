"""Test whether anchor head score fields predict useful changes of the current attention support."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from current_blocks import BlockMeans,CurrentReader
from layer_history import REV,digest
from natural_decode import prefill
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


LAYERS = (3,9,15,21)
STEPS = tuple(range(3,63,8))
NAMES = ("anchor","wide","refine","current","full_fit","probe_fit","shift_fit")


def predictions(anchor,target,seed):
    # Each row is one historical block and each column one anchor or target head.
    center = anchor.mean(0)
    x = (anchor-center)/anchor.std(0).clip(1e-7)
    y = target-target.mean(0)
    beta = np.linalg.lstsq(x,y,rcond=1e-8)[0]
    full = x@beta
    shifted = np.roll(x,len(x)//2,axis=0)
    wrong = shifted@np.linalg.lstsq(shifted,y,rcond=1e-8)[0]
    ix = np.random.default_rng(seed).choice(len(x),64,replace=False)
    obs = x[ix]-x[ix].mean(0)
    residual = (target-anchor)[ix]
    b = np.linalg.solve(obs.T@obs+.64*np.eye(obs.shape[1]),obs.T@(residual-residual.mean(0)))
    probe = anchor+(x-x[ix].mean(0))@b+residual.mean(0)
    # Compare explained variance after removing offsets, which never affect ordering.
    energy = (y*y).sum(0).clip(1e-12)
    diagonal = x*(x*y).sum(0)/(x*x).sum(0).clip(1e-12)
    r2 = {name:(1-((v-v.mean(0)-y)**2).sum(0)/energy).tolist()
          for name,v in (("univariate",diagonal),("full_fit",full),("probe_fit",probe),("shift_fit",wrong))}
    return {"full_fit":full,"probe_fit":probe,"shift_fit":wrong},r2


def highest(array,k):
    return np.argpartition(-array,k-1,axis=0)[:k].T.copy()


def support_indices(anchor,target,fit):
    proposal = highest(anchor,512)
    partial = np.take_along_axis(target.T,proposal,axis=1)
    chosen = np.argpartition(-partial,127,axis=1)[:,:128]
    result = dict(anchor=highest(anchor,128),wide=highest(anchor,256),
                  refine=np.take_along_axis(proposal,chosen,axis=1),current=highest(target,128))
    result.update({name:highest(v,128) for name,v in fit.items()})
    return result


def local_errors(module,q,k,v,scaling,reader,sets):
    h,d = q.shape[1],q.shape[-1]
    scores = (q@k.transpose(-1,-2))*scaling
    scores[...,reader.end:].fill_(-torch.inf)
    prob = scores[0,:,0].float().softmax(-1)
    masses = prob.unflatten(-1,(-1,8)).sum(-1)
    vectors = (prob[...,None]*v[0].float()).unflatten(1,(-1,8)).sum(2)
    local = reader.local//8
    near_mass = masses[:,:2].sum(1)+masses[:,local:].sum(1)
    near_value = vectors[:,:2].sum(1)+vectors[:,local:].sum(1)
    full = vectors.sum(1)
    raw = {}
    errors = []
    heads = reader.heads
    for name in NAMES:
        index = torch.from_numpy(sets[name]).to(q.device)+2
        mass = near_mass+masses[heads,index].sum(1)
        value = (near_value+vectors[heads,index].sum(1))/mass[:,None]
        errors.append((value-full).flatten())
        raw[name] = dict(mass=mass.mean().item())
    output = F.linear(torch.stack([full.reshape(h*d),*errors]),module.o_proj.weight.float())
    norm = output.square().sum(-1).tolist()
    for name,err in zip(NAMES,norm[1:]):
        raw[name]["wo_error_sq"] = err
    return raw,norm[0]


class SpanReader(CurrentReader):
    def __init__(self,bank,capacity,heads,device,prefix,book,write):
        super().__init__("all_mean4096",bank,capacity,heads,device)
        self.prefix,self.book,self.write = prefix,book,write

    def begin(self,pos):
        super().begin(pos)
        self.anchor = {}

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        slot = self.count
        result = super().__call__(module,q,k,v,mask,scaling,dropout,**kwargs)
        j,layer = self.pos-self.prefix,module.layer_idx
        if j not in STEPS or layer not in LAYERS:
            return result
        ck,_ = self.bank.buffers[slot]
        current = ((q@ck.transpose(-1,-2))*scaling)[0,:,0,2:self.local//8].float().cpu().numpy().T.astype(np.float64)
        depth = slot//24+1
        if depth==1:
            self.anchor[layer] = current
            return result
        anchor = self.anchor[layer]
        fits,r2 = predictions(anchor,current,440000+self.book*100000+j*1000+slot)
        sets = support_indices(anchor,current,fits)
        raw,energy = local_errors(module,q,k,v,scaling,self,sets)
        self.write(kind="site",i=self.book,j=j,layer=layer,depth=depth,remote_blocks=len(current),
                   output_energy=energy,r2=r2,errors=raw)
        return result


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    raw = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if raw[-1]["kind"]!="complete" or raw[0]["revision"]!=REV:
        raise ValueError("invalid E042 capture")
    ref = {(r["i"],r["j"]):r for r in raw if r["kind"]=="token" and r["arm"]=="all_mean4096"}
    docs = {r["name"]:r for r in raw if r["kind"]=="document"}
    prefix = raw[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),layers=LAYERS,steps=STEPS,
              depths=[2,3,4],heads=model.config.num_attention_heads,methods=NAMES)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("changed text")
            ids = cpu.to(args.device)
            bank = prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width = True
            means = BlockMeans(bank,keys_only=True)
            reader = SpanReader(means,len(ids),model.config.num_attention_heads,args.device,prefix,i,write)
            pos_ids = torch.arange(len(ids),device=args.device)
            write(kind="document",i=i,name=name,token_sha256=digest(cpu))
            with patch.object(source,"eager_attention_forward",reader):
                for pos in range(prefix,len(ids)-1):
                    bank.pos = pos
                    reader.begin(pos)
                    lp = decode(model,bank,ids[pos:pos+1][None],pos_ids[pos:pos+1],4).float().log_softmax(-1)
                    expect = ref[i,pos-prefix]
                    lab = int(cpu[pos+1])
                    nll = -float(lp[lab])
                    if (reader.count!=96 or lab!=expect["label"] or int(lp.argmax())!=expect["top"]
                            or abs(nll-expect["nll"])>.0001):
                        raise ValueError("reference trajectory differs")
            del reader,means,bank
            if args.device=="musa":
                torch.musa.empty_cache()
            seconds = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=seconds,checked_tokens=len(ids)-prefix-1)
            print("captured",i,round(seconds,1),flush=True)
            if i==0 and seconds>60:
                write(kind="resource_gate",second_document=False)
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
