"""Capture attention mass that is already visible before choosing the late recurrent reads."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import DynamicCache

from layer_history import REV, digest
from natural_decode import prefill
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


class AttentionMass:
    def begin(self,pos):
        self.end = pos+1
        self.local = (pos//16-1)*16
        self.rows = []

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        if mask is not None or dropout or module.layer_idx != len(self.rows):
            raise ValueError("unexpected first-loop order")
        scores = (q @ k.transpose(-1,-2))*scaling
        scores[...,self.end:].fill_(-torch.inf)
        prob = scores.float().softmax(-1)
        h = q.shape[1]
        far = prob[0,:,0,16:self.local].reshape(h,-1,8).sum(-1)
        kept = far.topk(64,dim=-1).values.sum(-1)
        omitted = far.sum(-1)-kept
        self.rows.append(omitted)
        return (prob.to(v.dtype) @ v).transpose(1,2).contiguous(), None


def short_check(model,source,ids,device):
    prefix = 896
    bank = prefill(model,source,ids[:prefix],prefix+16,device,loops=1)
    bank.fixed_width = True
    dynamic = DynamicCache()
    dynamic.append_new_layers(95)
    model(input_ids=ids[:prefix][None],past_key_values=dynamic,use_cache=True,logits_to_keep=1,exit_at_step=0)
    x = ids[prefix:prefix+1][None]
    ref = model(input_ids=x,past_key_values=dynamic,use_cache=True,exit_at_step=0).logits[0,-1].float().log_softmax(-1)
    reader = AttentionMass()
    reader.begin(prefix)
    with patch.object(source,"eager_attention_forward",reader):
        lp = decode(model,bank,x,torch.tensor([prefix],device=device),1).float().log_softmax(-1)
    kl = (ref.exp()*(ref-lp)).sum().item()
    if not kl < .005 or len(reader.rows)!=24:
        raise ValueError("short native or causal mask mismatch")
    return kl


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    trace = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if trace[0]["revision"]!=REV or trace[-1]["kind"]!="complete":
        raise ValueError("invalid E037 reference")
    documents = {r["name"]:r for r in trace if r["kind"]=="document"}
    prefix = trace[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,remote_tokens=512)
        for i,(name,offset,cpu_ids) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            if digest(cpu_ids)!=documents[name]["token_sha256"] or offset!=documents[name]["char_offset"]:
                raise ValueError("natural book changed")
            ids = cpu_ids.to(args.device)
            if i==0:
                write(kind="check",native_kl=short_check(model,source,ids,args.device))
            bank = prefill(model,source,ids[:prefix],len(ids),args.device,loops=1)
            bank.fixed_width = True
            positions = torch.arange(len(ids),device=args.device)
            reader = AttentionMass()
            write(kind="document",i=i,name=name,token_sha256=digest(cpu_ids))
            with patch.object(source,"eager_attention_forward",reader):
                for pos in range(prefix,len(ids)-1):
                    bank.pos = pos
                    reader.begin(pos)
                    logits = decode(model,bank,ids[pos:pos+1][None],positions[pos:pos+1],1)
                    lp = logits.float().log_softmax(-1)
                    entropy = -(lp.exp()*lp).sum().item()
                    mass = torch.stack(reader.rows).cpu()
                    if mass.shape!=(24,16) or not ((mass>=-1e-5)&(mass<=1.00001)).all():
                        raise ValueError("invalid per-head omitted probability")
                    write(kind="token",i=i,j=pos-prefix,mean_mass=mass.mean().item(),entropy=entropy,
                          mass_by_layer=mass.mean(-1).tolist(),min_mass=mass.min().item(),max_mass=mass.max().item())
            del bank
            if args.device=="musa":
                torch.musa.empty_cache()
            seconds = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=seconds)
            print("captured",name,round(seconds,2),flush=True)
            if i==0 and seconds>50:
                write(kind="resource_gate",second_document=False)
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
