"""Compare oracle rank-limited deep-cache differences by their effect on real continuations."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import request_budget
from core_depth_report import read
from history_rows import install
from layer_history import REV, digest
from natural_decode import run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt, reader_for
from recurrent_prefill import quality
from unrefined_history import last_with


MODES = ("svd","unrot","kq","visible","future")
PROMPT = ("svd","unrot","visible")


class Rotary:
    def __init__(self, model, source, sample, count):
        pos = torch.arange(count, device=sample.device)
        cos,sin = model.model.rotary_emb(sample,pos[None])
        self.cos,self.sin = cos[0].float(),sin[0].float()
        self.square = self.cos.square()+self.sin.square()
        self.half = source.rotate_half

    def remove(self, x, rows=slice(None)):
        return (x*self.cos[rows]-self.half(x)*self.sin[rows])/self.square[rows]

    def apply(self, x, rows=slice(None)):
        return x*self.cos[rows]+self.half(x)*self.sin[rows]


def prefill_with_queries(model,source,ids,capacity):
    n=len(ids)
    positions=torch.linspace(n-2048,n-2,128,device=ids.device).round().long()
    original=request_budget.fused
    queries={}
    visits=0
    def capture(module,q,k,v,mask,scaling,**kwargs):
        nonlocal visits
        depth,layer=divmod(visits,24)
        visits+=1
        if depth==1:
            queries[layer]=q[0,:,positions].contiguous()
        return original(module,q,k,v,mask,scaling,**kwargs)
    with patch.object(request_budget,"fused",capture):
        bank,_=request_budget.prefill(model,source,ids,capacity,"musa_flash",1)
    if visits!=96 or len(queries)!=24:
        raise ValueError("missing second-loop prompt queries")
    return bank,positions,queries


class FutureReads:
    def __init__(self,bank):
        self.bank=bank
        self.weights=[k.new_zeros((k.shape[1],bank.capacity),dtype=torch.float32) for k,v in bank.buffers[:24]]
        self.queries=[[] for _ in range(24)]
        self.responses=[[] for _ in range(24)]
        self.mass=[[] for _ in range(24)]

    def observe(self,layer,q,k,ids,pos,scale):
        end=self.bank.prefix-1
        base=self.bank.buffers[24+layer][1][0]
        deep=self.bank.buffers[48+layer][1][0]
        if ids is None:
            scores=((q@k.transpose(-1,-2))*scale)[0,:,0].float()
            scores[:,pos+1:]=-torch.inf
            p=scores.softmax(-1)[:,:end]
            delta=deep[:,:end].float()-base[:,:end].float()
            self.weights[layer][:,:end]+=p
        else:
            h=torch.arange(q.shape[1],device=q.device)[:,None]
            keys=k[0,h,ids]
            scores=((q[0]@keys.transpose(1,2))*scale)[:,0].float()
            p=scores.softmax(-1)*(ids<end)
            self.weights[layer].scatter_add_(1,ids,p)
            delta=deep[h,ids].float()-base[h,ids].float()
        self.queries[layer].append(q[0,:,0].float())
        self.responses[layer].append((p[:,None]@delta)[:,0])
        self.mass[layer].append(p.sum(-1,keepdim=True))

    def moments(self,layer,end,mean):
        q=torch.stack(self.queries[layer],1)
        if q.shape[1]!=128:
            raise ValueError("incomplete future query set")
        response=torch.stack(self.responses[layer],1)-torch.stack(self.mass[layer],1)*mean
        return q,self.weights[layer][:,:end],response


class ObserveReader:
    def __init__(self,base,observations,dense):
        self.base,self.observations,self.dense=base,observations,dense

    @property
    def count(self):
        return self.base.count

    def begin(self,pos):
        self.pos=pos
        self.base.begin(pos)

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        depth,layer=divmod(self.count,24)
        result=self.base(module,q,k,v,mask,scaling,**kwargs)
        if depth>=2:
            ids=None if self.dense else self.base.selected[layer]
            self.observations.observe(layer,q,k,ids,self.pos,scaling)
        return result


def decode_path(model,source,bank,ids,device,observations=None):
    if observations is None:
        first=last_prompt(model,source,bank,ids)
    else:
        def wrap(base,bank,arm,dense):
            return ObserveReader(base,observations,dense)
        first=last_with(model,source,bank,ids,"capture",wrap)
    core=reader_for(bank,model,device)
    reader=core if observations is None else ObserveReader(core,observations,False)
    suffix,_=run_arm(model,source,bank,ids,bank.prefix,"shared4096",device,reader)
    return torch.cat((first[None],suffix))


def prompt_moments(queries,k,positions,centered_values):
    columns=torch.arange(k.shape[1],device=k.device)
    weight=k.new_zeros(k.shape[:2],dtype=torch.float32)
    responses=[]
    for start in range(0,len(positions),16):
        q=queries[:,start:start+16]
        scores=((q@k.transpose(1,2))*(q.shape[-1]**-.5)).float()
        scores.masked_fill_(columns>positions[start:start+16,None],-torch.inf)
        p=scores.softmax(-1)
        weight+=p.sum(1)
        responses.append(p@centered_values)
    return queries.float(),weight,torch.cat(responses,1)


def gram(x,weights=None):
    y=x if weights is None else x*weights[:,:,None]
    return x.transpose(1,2)@y


def basis(cov,metric=None):
    """Weighted Eckart–Young approximation in the channel metric, with stable query whitening."""
    device=cov.device
    cov=cov.cpu().double()
    if metric is not None:
        m=metric.cpu().double()
        diag=m.diagonal(dim1=-2,dim2=-1)
        diag.add_(.001*diag.mean(1,keepdim=True).clamp_min(1e-10))
        ev,axis=torch.linalg.eigh(m)
        std=ev.clamp_min(1e-14).sqrt()
        root=(axis*std[:,None])@axis.transpose(1,2)
        inv=(axis/std[:,None])@axis.transpose(1,2)
        cov=root@cov@root
    ev,axis=torch.linalg.eigh(cov)
    ev=ev.flip((-1,)).clamp_min(0)
    axis=axis.flip((-1,))[:,:,:32]
    analysis=axis if metric is None else root@axis
    synthesis=axis.transpose(1,2) if metric is None else axis.transpose(1,2)@inv
    retained={r:float((ev[:,:r].sum(1)/ev.sum(1).clamp_min(1e-14)).mean()) for r in (16,32)}
    return analysis.to(device,torch.float32),synthesis.to(device,torch.float32),retained


class DeepDifferences:
    def __init__(self,bank,model,source,positions,queries,future):
        self.bank=bank
        self.end=bank.prefix-1
        self.rotary=Rotary(model,source,bank.buffers[0][0],self.end)
        self.exact={}
        self.means={}
        self.transforms={}
        self.energy=[]
        for l in range(24):
            inputs=[t[0,:,:self.end] for t in bank.buffers[24+l]]
            deep=[t[0,:,:self.end] for t in bank.buffers[48+l]]
            delta=[y.float()-x.float() for x,y in zip(inputs,deep,strict=True)]
            mean=[x.mean(1,keepdim=True) for x in delta]
            visible=prompt_moments(queries[l],inputs[0],positions,delta[1]-mean[1])
            later=future.moments(l,self.end,mean[1])
            o=model.model.layers[l].self_attn.o_proj.weight.float().reshape(-1,16,128).transpose(0,1)
            output_metric=gram(o)
            for c in (0,1):
                self.exact[l,c]=deep[c].cpu()
                self.means[l,c,"raw"]=mean[c]
                centered=delta[c]-mean[c]
                cov=gram(centered)
                modes={"svd":basis(cov)}
                if c==0:
                    unrot=self.rotary.remove(delta[c])
                    self.means[l,c,"unrot"]=unrot.mean(1,keepdim=True)
                    modes["unrot"]=basis(gram(unrot-self.means[l,c,"unrot"]))
                else:
                    modes["unrot"]=modes["svd"]
                modes["kq"]=basis(cov,gram(later[0]) if c==0 else output_metric)
                for name,(q,weights,response) in (("visible",visible),("future",later)):
                    modes[name]=basis(gram(centered,weights),gram(q)) if c==0 else basis(gram(response),output_metric)
                for name,(a,b,e) in modes.items():
                    self.transforms[l,c,name]=(a,b)
                    self.energy.append(dict(layer=l,component=c,mode=name,retained=e))

    def apply(self,arm):
        mean_only=arm=="mean"
        mode,rank=("unrot",0) if mean_only else arm.split("_")
        for l in range(24):
            for c in (0,1):
                base=self.bank.buffers[24+l][c][0,:,:self.end].float()
                unrot=c==0 and mode=="unrot"
                mean=self.means[l,c,"unrot" if unrot else "raw"]
                if mean_only:
                    correction=mean
                else:
                    delta=self.exact[l,c].to(base.device).float()-base
                    if unrot:
                        delta=self.rotary.remove(delta)
                    a,b=self.transforms[l,c,mode]
                    r=int(rank)
                    correction=(delta-mean)@a[:,:,:r]@b[:,:r]+mean
                if unrot:
                    correction=self.rotary.apply(correction)
                result=(base+correction).bfloat16()
                for depth in (2,3):
                    self.bank.buffers[24*depth+l][c][0,:,:self.end].copy_(result)


def passes(metric):
    return metric["kl"]<=.02 and metric["nll_excess"]<=.05


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    ref=read(args.reference)
    if ref[0]["revision"]!=REV:
        raise ValueError("different model")
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    controls={(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    model,tok,source=load_ouro(args.ouro,args.device)
    n=ref[0]["prefix"]
    paths=["native","three","two","mean",*(m+"_16" for m in MODES)]
    add32=False
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,prefix=n,torch=str(torch.__version__),modes=MODES,
              device=torch.musa.get_device_name(),max_rank=32)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            doc=docs[name]
            if (offset,digest(cpu),cpu[n:].tolist())!=(doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different prompt or continuation")
            ids=cpu.to(args.device)
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"])
            bank,positions,queries=prefill_with_queries(model,source,ids[:n],len(ids))
            metrics={}
            arms=paths.copy()
            if i and add32:
                arms.extend(m+"_32" for m in MODES)
            prepared=None
            for arm in arms:
                observations=None
                if arm in ("two","three"):
                    install(bank,None,arm,None,args.device)
                if arm=="three":
                    observations=FutureReads(bank)
                if arm not in ("native","three","two"):
                    prepared.apply(arm)
                outputs=decode_path(model,source,bank,ids,args.device,observations)
                if arm=="native":
                    teacher=outputs
                metric=quality(outputs,teacher,cpu[n:])
                metrics[arm]=metric
                write(kind="arm",i=i,arm=arm,**metric)
                if arm in ("native","three","two"):
                    old=controls[i,arm]
                    if abs(old["kl"]-metric["kl"])>.001 or max(
                            abs(a-b) for a,b in zip(old["nll"],metric["nll"],strict=True))>.02:
                        raise ValueError("failed original full request control")
                print(i,arm,round(metric["kl"],5),round(metric["nll_excess"],4),round(perf_counter()-tick,1),flush=True)
                if arm=="three":
                    prepared=DeepDifferences(bank,model,source,positions,queries,observations)
                    write(kind="geometry",i=i,prompt_count=len(positions),future_count=len(observations.queries[0]),
                          basis_metric_by_layer=prepared.energy)
                if i==0 and arm=="future_16":
                    add32=not any(passes(metrics[m+"_16"]) for m in PROMPT)
                    if add32:
                        arms.extend(m+"_32" for m in MODES)
                    write(kind="rank_decision",add32=add32)
            elapsed=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            if i==0 and elapsed>185:
                break
            del bank,prepared,queries,observations
            torch.musa.empty_cache()
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
