"""Measure full-vocabulary directions from grouped sign weights after four real quantized loops."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from candidate_margins import FourBit, documents
from causal_control import REV
from huginn_runtime import initial, load_model, step, sync
from logit_direction import digest, read
from merged_frontier import MergedWeights, WEIGHTS
from midpoint_response import token_digest
from return_head import coda
from sparse_score_bound import positions
from unscaled_switch import DirectSwitch
from weight_span import GROUP, normal_codebook


DEPTHS=(2,3,4,5,6,7,8,10)
SAVED=("q4_4","q4_6","q4_8","anchor_6","anchor_8","absolute_6","absolute_8")


class SignedLinear(DirectSwitch):
    def __init__(self,module,levels):
        super().__init__(module,0,levels)
        w=self.banks[4]
        sign_weights=torch.empty_like(w)
        width=w.shape[1]
        groups=(width+GROUP-1)//GROUP
        for start in range(0,len(w),256):
            section=slice(start,start+256)
            values=w[section].float()
            padded=F.pad(values.abs(),(0,groups*GROUP-width)).reshape(len(values),groups,GROUP)
            scales=padded.sum(-1)
            scales[:,:-1]/=GROUP
            scales[:,-1]/=width-(groups-1)*GROUP
            scales=scales.half().float().repeat_interleave(GROUP,dim=1)[:,:width]
            sign_weights[section]=torch.where(values<0,-scales,scales).to(w.dtype)
        self.banks[1]=sign_weights
        self.mode=4

    def audit(self):
        q4=self.banks[4][:2].float().cpu().numpy()
        physical=self.banks[1][:2].float().cpu().numpy()
        samples=[]
        for row in range(2):
            for lo in (0,((q4.shape[1]-1)//GROUP)*GROUP):
                vals=q4[row,lo:lo+GROUP]
                codes=np.packbits(vals<0)
                scale=np.float16(np.mean(np.abs(vals),dtype=np.float64))
                rebuilt=np.where(np.unpackbits(codes)[:len(vals)]>0,-np.float32(scale),np.float32(scale))
                expected=torch.from_numpy(rebuilt).bfloat16().float().numpy()
                if not np.array_equal(expected,physical[row,lo:lo+GROUP]):
                    raise ValueError("sign or tail-group scale reconstruction differs")
                samples.append(dict(row=row,start=lo,count=len(vals),packed=codes.tobytes().hex(),scale=float(scale)))
        return dict(shape=list(self.module.weight.shape),groups=len(self.module.weight)*((q4.shape[1]+GROUP-1)//GROUP),
                    samples=samples)

    def __call__(self,x):
        if self.mode=="capture":
            self.x0=x
            self.y0=F.linear(x,self.banks[4])
            return self.y0
        if self.mode=="anchor":
            dx=(x.float()-self.x0.float()).to(x.dtype)
            return (self.y0.float()+F.linear(dx,self.banks[1]).float()).to(x.dtype)
        return F.linear(x,self.banks[self.mode])


def selected_metrics(scores, teacher, labels):
    lp=scores.log_softmax(-1)
    return dict(kl=(teacher.exp()*(teacher-lp)).sum(-1).cpu().numpy(),
                nll=(-lp.gather(1,labels[:,None])[:,0]).cpu().numpy(),
                top=scores.argmax(-1).cpu().numpy().astype(np.int32))


@torch.inference_mode()
def main(args):
    started=perf_counter()
    torch.set_num_threads(4)
    panel,capture=read(args.panel),read(args.capture)
    fit=json.loads(args.schedules.read_text())
    if (panel[-1]["kind"]!="complete" or capture[-1]["positions"]!=896
            or panel[0]["revision"]!=REV or capture[0]["revision"]!=REV or fit["model_revision"]!=REV
            or digest(args.books)!=panel[0]["pg19_panel_sha256"]
            or digest(args.assets/"test.parquet")!=panel[0]["wiki_test_sha256"]):
        raise ValueError("registered panel or model changed")
    original={(r["corpus"],r["i"]):r for r in panel if r["kind"]=="document"}
    choices={(r["corpus"],r["i"],r["arm"]):r["chosen"] for r in panel if r["kind"]=="arm"}
    sources={(r["corpus"],r["i"]):r for r in capture if r["kind"]=="document"}
    model,tok=load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    merged=MergedWeights(model,args.checkpoint)
    with merged.apply():
        quant_merged=FourBit(model)
    levels={b:normal_codebook(b) for b in (2,3,4)}
    layers=[SignedLinear(m,levels) for block in model.transformer.core_block
            for m in (block.attn.Wqkv,block.attn.proj,block.mlp.fc,block.mlp.proj)]
    def mode(name):
        for layer in layers:
            layer.mode=name
    def install():
        stack=ExitStack()
        for layer in layers:
            stack.enter_context(patch.object(layer.module,"forward",layer))
        return stack
    layout=[l.audit() for l in layers]
    first=model.transformer.core_block[0].attn
    args.scratch.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    metrics=[]
    disk=0
    with (args.output/"capture.jsonl").open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=panel[0]["wiki_revision"],books_sha256=digest(args.books),
             wiki_sha256=panel[0]["wiki_test_sha256"],merged_sha256=WEIGHTS,group=GROUP,layers=layout,
             adapter_bytes=model.transformer.adapter.weight.numel()*2,
             prelude=len(model.transformer.prelude),coda=len(model.transformer.coda),core=len(model.transformer.core_block),
             kv_heads=first.n_kv_heads,head_dim=first.head_dim,prepared_seconds=perf_counter()-started,
             torch=str(torch.__version__),transformers=transformers.__version__,card=torch.musa.get_device_name(),
             hashes={str(p):digest(p) for p in (args.panel,args.capture,args.schedules,args.protocol,Path(__file__))})
        for domain,i,meta,cpu in documents(args,tok):
            rec=original[domain,i]
            src=sources[domain,i]
            key=token_digest(cpu)
            chosen=positions(key,len(cpu)-1)
            if (rec["meta"]!=meta or key!=rec["token_sha256"] or key!=src["token_sha256"]
                    or rec["seed"]!=src["seed"] or chosen!=src["positions"]):
                raise ValueError("wrong token or seed")
            path=args.raw_teacher/src["file"]
            if digest(path)!=src["file_sha256"]:
                raise ValueError("teacher file changed")
            with np.load(path,allow_pickle=False) as pack:
                true_bits=np.ascontiguousarray(pack["bits"][:,2])
            teacher=torch.from_numpy(true_bits.view(np.int16)).view(torch.bfloat16).to("musa").float().log_softmax(-1)
            ids=cpu.to("musa")
            pos=torch.arange(len(ids)-1,device=ids.device)
            keep=torch.tensor(chosen,device=ids.device)
            freq=model.freqs_cis.index_select(1,pos)
            e,_=model.embed_inputs(ids[None,:-1],position_ids=pos)
            h0=initial(model,e,rec["seed"])
            labels=ids[1:][keep]
            stored,results={},{}
            anchors={}
            audit={}
            def observe(arm,h,verify=None):
                scores=coda(model,h,freq)[0]
                if verify and scores.argmax(-1).tolist()!=choices[domain,i,verify]:
                    raise ValueError(f"fixed previous full-sequence output differs: {domain}/{i}/{arm}")
                scores=scores[keep]
                results[arm]=selected_metrics(scores,teacher,labels)
                if arm in SAVED:
                    packed=scores.bfloat16()
                    if not torch.equal(packed.float(),scores):
                        raise ValueError("raw BF16 logit export is lossy")
                    stored[arm]=packed.cpu().view(torch.int16).numpy().view(np.uint16)
            with install():
                for bits in (2,3,4):
                    h=h0
                    for t in range(1,11):
                        mode("capture" if bits==4 and t==4 else bits)
                        h=step(model,h,e,freq,t)
                        if bits==4 and t==4:
                            anchors["four"]=h
                        if t in DEPTHS:
                            verify=f"q{t}" if bits==4 and t in (4,5,8) else None
                            observe(f"q{bits}_{t}",h,verify)
                for label,m in (("anchor","anchor"),("absolute",1)):
                    mode(m)
                    h=anchors["four"]
                    if label=="anchor" and i==0:
                        exact=all(torch.equal(l(l.x0),l.y0) for l in layers)
                        if not exact:
                            raise ValueError("anchor failed zero-displacement equality")
                        audit["zero_displacement_layers"]=len(layers)
                    for t in range(5,9):
                        h=step(model,h,e,freq,t)
                        if t in (6,8):
                            observe(f"{label}_{t}",h)
                    if label=="anchor" and i==0:
                        two=coda(model,torch.cat((anchors["four"],h)),freq)[:,keep]
                        reference=torch.stack([torch.from_numpy(stored[a].view(np.int16)).view(torch.bfloat16)
                                               for a in ("q4_4","anchor_8")]).to("musa").float()
                        audit["co_read_max_logit"]=float((two-reference).abs().max())
                        audit["co_read_top_differences"]=int((two.argmax(-1)!=reference.argmax(-1)).sum())
            for l in layers:
                l.x0=l.y0=None
            with merged.apply(),quant_merged.apply():
                for label,scale in (("unit",[1.]*4),("phase",fit["fits"]["merged"]["phase"])):
                    h=h0
                    for t,g in enumerate(scale,1):
                        h=step(model,h,e if g==1. else e*g,freq,t)
                    observe(f"merged_q4_{label}",h)
            raw_path=args.scratch/f"{domain}-{i:02d}.npz"
            with raw_path.open("xb") as f:
                np.savez(f,**stored)
            n=len(chosen)
            row={f"{a}__{k}":v for a,values in results.items() for k,v in values.items()}
            row.update(domain=np.full(n,domain),document=np.full(n,i),position=np.array(chosen),
                       target=labels.cpu().numpy().astype(np.int32),teacher_top=teacher.argmax(-1).cpu().numpy().astype(np.int32))
            metrics.append(row)
            disk+=raw_path.stat().st_size
            emit(kind="document",domain=domain,i=i,positions=chosen,seed=rec["seed"],meta=meta,token_sha256=key,
                 file=raw_path.name,sha256=digest(raw_path),teacher_file=src["file"],teacher_sha256=src["file_sha256"],
                 mean_kl={a:float(z["kl"].mean()) for a,z in results.items()},audit=audit)
            if torch.musa.max_memory_allocated()>33*2**30 or disk>.85*2**30:
                raise MemoryError("registered scratch or card budget exceeded")
        with (args.output/"metrics.npz").open("xb") as f:
            np.savez_compressed(f,**{k:np.concatenate([r[k] for r in metrics]) for k in metrics[0]})
        sync("musa")
        emit(kind="complete",positions=sum(len(r["target"]) for r in metrics),disk=disk,seconds=perf_counter()-started,
             peak_bytes=torch.musa.max_memory_allocated(),metrics_sha256=digest(args.output/"metrics.npz"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","books","panel","capture","raw_teacher","schedules","checkpoint","protocol","scratch","output"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
