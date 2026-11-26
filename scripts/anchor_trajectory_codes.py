"""Calibrate a low-rank dictionary on paid, causally preceding third-loop rows."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import transformers

import real_row_refresh
from core_depth_report import read
from huginn_runtime import sync
from layer_history import REV, digest
from observable_history import Rotary, decode_path
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from real_row_refresh import SparseBuild
from recurrent_prefill import quality
from refresh_fidelity import agreement
from refresh_storage import CompactBank
from request_budget import prefill


PREFIX, SUFFIX, RANK, CHUNK = 1024, 3072, 64, 2048


def support(n):
    if n % 64 or n <= PREFIX+SUFFIX:
        raise ValueError("insufficient aligned context")
    return list(range(PREFIX//64))+list(range((n-SUFFIX)//64,n//64))


def paid_trace(model,source,ids,n,device):
    blocks=support(n)
    engine=SparseBuild("split",device,blocks)
    visible=[]
    original=real_row_refresh.two_prompt_states
    def capture(model,words,positions):
        states=original(model,words,positions)
        visible.extend(state[0] for state in states)
        return states
    start=perf_counter()
    with (patch.object(real_row_refresh,"two_prompt_states",capture),
          patch.object(real_row_refresh,"SharedPromptBank",partial(CompactBank,active=PREFIX+SUFFIX))):
        bank,_=engine(model,source,ids[:n],len(ids),"preset")
    if len(visible)!=2 or engine.last["block_ids"]!=blocks:
        raise ValueError("incomplete paid trajectory")
    rows=torch.tensor([r for b in blocks for r in range(64*b,64*b+64) if r<n-1],device=device)
    at=bank.maps[2][rows]
    actual=[[v[0].index_select(1,at) for v in pair] for pair in bank.buffers[48:72]]
    sync(device)
    return rows,actual,visible,{"build_and_extract_s":perf_counter()-start,"active":len(rows)+1,
                              "sparse_stage_s":engine.last["sparse_stage_s"]}


def flat(x):
    return x.transpose(0,1).reshape(x.shape[1],-1)


def gram_eigen(gram,r):
    vals,dirs=torch.linalg.eigh(gram.cpu().double())
    vals=vals.flip(0).clamp_min(0)
    if vals[r-1] <= vals[0]*1e-10:
        raise ValueError("insufficient independent anchor modes")
    return vals,dirs.flip(1)[:,:r].float().to(gram.device)


def inverse(gram):
    return torch.linalg.pinv(gram.cpu().double(),rtol=1e-9,hermitian=True).float().to(gram.device)


class Ridge:
    def __init__(self,features,targets):
        self.mean=[x.mean(0) for x in features]
        self.scale=[(x-m).square().mean().sqrt().clamp_min(1e-6) for x,m in zip(features,self.mean)]
        train=self.design(features)
        gram=train@train.T
        gram.diagonal().add_(.01*gram.diagonal().mean().clamp_min(1e-6))
        self.bias=targets.mean(0)
        dual=torch.linalg.solve(gram.cpu().double(),(targets-self.bias).cpu().double()).float().to(train.device)
        self.weight=train.T@dual

    def design(self,features):
        return torch.cat([(x-m)/s for x,m,s in zip(features,self.mean,self.scale,strict=True)],-1)

    def __call__(self,features):
        return self.design(features)@self.weight+self.bias


class LayerDictionary:
    def __init__(self,samples):
        self.mean=[x.mean(1,keepdim=True) for x in samples]
        self.scale=[(x-m).square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-6)
                    for x,m in zip(samples,self.mean)]
        self.train=self.standardize(samples)

    def standardize(self,pair):
        return torch.cat([flat((x-m)/s) for x,m,s in zip(pair,self.mean,self.scale,strict=True)],-1)

    def prepare(self,u):
        self.atoms=(u.T@self.train)/(len(u)**.5)
        self.gram=self.atoms@self.atoms.T
        self.inv=inverse(self.gram)
        self.local_targets=(self.train@self.atoms.T)@self.inv
        del self.train

    def components(self,code):
        normal=code@self.atoms
        result=[]
        for part,m,s in zip(normal.chunk(2,-1),self.mean,self.scale,strict=True):
            delta=part.reshape(len(code),m.shape[0],m.shape[-1]).transpose(0,1)
            result.append(delta*s+m)
        return result


def differences(rot,base,other,at):
    return [rot.remove(other[0].float()-base[0].float(),at),other[1].float()-base[1].float()]


def local_features(bank,layer,at,rot,both):
    second=[x[0,:,at] for x in bank.buffers[24+layer]]
    fields=[flat(rot.remove(second[0].float(),at)),flat(second[1].float())]
    if both:
        first=[x[0,:,at] for x in bank.buffers[layer]]
        fields.extend(flat(d) for d in differences(rot,first,second,at))
    return fields


def boundary_features(visible,at,both):
    newer=visible[1][at].float()
    return [newer,newer-visible[0][at].float()] if both else [newer]


class Trajectory:
    def __init__(self,bank,actual,visible,rot,device):
        self.start,self.stop=PREFIX,bank.prefix-SUFFIX
        self.train_at=torch.arange(0,PREFIX,2,device=device)
        self.layers=[]
        gram=torch.zeros((len(self.train_at),len(self.train_at)),device=device)
        for l in range(24):
            src=[x[0,:,self.train_at] for x in bank.buffers[24+l]]
            target=[x[:,self.train_at] for x in actual[l]]
            layer=LayerDictionary(differences(rot,src,target,self.train_at))
            gram.add_(layer.train@layer.train.T)
            self.layers.append(layer)
        vals,u=gram_eigen(gram,RANK)
        self.energy=float(vals[:RANK].sum()/vals.sum())
        for layer in self.layers:
            layer.prepare(u)
        self.joint_inverse=inverse(sum(l.gram for l in self.layers))
        self.global_codes={}
        for both,name in ((False,"global_single"),(True,"global_pair")):
            ridge=Ridge(boundary_features(visible,self.train_at,both),u*(len(u)**.5))
            self.global_codes[name]=torch.cat([ridge(boundary_features(visible,at,both)) for at,_ in self.chunks()])

    def chunks(self):
        for a in range(self.start,self.stop,CHUNK):
            b=min(self.stop,a+CHUNK)
            yield slice(a,b),slice(a-self.start,b-self.start)

    def oracle_codes(self,bank,truth,rot):
        count=self.stop-self.start
        device=self.train_at.device
        rhs=torch.zeros(count,RANK,device=device)
        self.local_oracle=[]
        for l,layer in enumerate(self.layers):
            local=torch.empty_like(rhs)
            for at,index in self.chunks():
                src=[x[0,:,at] for x in bank.buffers[24+l]]
                target=[x[:,index] for x in truth[l]]
                y=layer.standardize(differences(rot,src,target,at))
                xy=y@layer.atoms.T
                rhs[index].add_(xy)
                local[index]=xy@layer.inv
            self.local_oracle.append(local)
        self.global_codes["global_oracle"]=rhs@self.joint_inverse

    def install(self,bank,actual,rows,truth,rot,arm):
        errors=[]
        for l,layer in enumerate(self.layers):
            destinations=[x[0] for x in bank.buffers[48+l]]
            shallow=[x[0] for x in bank.buffers[24+l]]
            stats=torch.zeros(2,2,device=rows.device,dtype=torch.float64)
            local=arm in ("layer_single","layer_pair")
            both=arm=="layer_pair"
            if local:
                fit=Ridge(local_features(bank,l,self.train_at,rot,both),layer.local_targets)
            for dst,paid in zip(destinations,actual[l],strict=True):
                dst.index_copy_(1,rows,paid)
            for at,index in self.chunks():
                if arm=="true_missing":
                    values=[x[:,index] for x in truth[l]]
                elif arm=="copy":
                    values=[x[:,at] for x in shallow]
                else:
                    code=(fit(local_features(bank,l,at,rot,both)) if local else
                          self.local_oracle[l][index] if arm=="layer_oracle" else self.global_codes[arm][index])
                    k,v=layer.components(code)
                    values=[(shallow[0][:,at].float()+rot.apply(k,at)).to(shallow[0].dtype),
                            (shallow[1][:,at].float()+v).to(shallow[1].dtype)]
                for c,(out,val) in enumerate(zip(destinations,values,strict=True)):
                    out[:,at].copy_(val)
                    target=truth[l][c][:,index].float()
                    stats[c,0]+=(target-val.float()).square().sum()
                    stats[c,1]+=(target-shallow[c][:,at].float()).square().sum()
            for c,dst in enumerate(destinations):
                bank.buffers[72+l][c][0,:,:bank.prefix-1].copy_(dst[:,:bank.prefix-1])
            errors.append(stats.tolist())
        return errors


def check():
    gen=torch.Generator().manual_seed(11101)
    code=torch.randn(24,4,generator=gen)
    # The two components have deliberately different scales, heads and directions.
    layers=[]
    for _ in range(3):
        x=code@torch.randn(4,24,generator=gen)
        samples=[v.reshape(24,3,4).transpose(0,1).contiguous() for v in x.chunk(2,-1)]
        layers.append((LayerDictionary(samples),samples))
    _,u=gram_eigen(sum(l.train@l.train.T for l,_ in layers),4)
    for l,s in layers:
        l.prepare(u)
        p=l.components(l.local_targets)
        if not all(torch.allclose(a,b,atol=2e-5,rtol=2e-5) for a,b in zip(p,s,strict=True)):
            raise ValueError("layer reconstruction or head layout mismatch")
    rows=[l.standardize(s)@l.atoms.T for l,s in layers]
    fitted=sum(rows)@inverse(sum(l.gram for l,_ in layers))
    if not torch.allclose(fitted,u*(len(u)**.5),atol=2e-5):
        raise ValueError("shared normal equations do not recover anchor coordinates")
    ridge=Ridge([code,code[:,1:]],code)
    if (ridge([code,code[:,1:]])-code).norm()/code.norm()>.02:
        raise ValueError("boundary ridge orientation")
    blocks=support(8192)
    if len(blocks)!=64 or blocks[:16]!=list(range(16)) or blocks[-48:]!=list(range(80,128)):
        raise ValueError("causal prefix or suffix addresses differ")


def qualifies(metric,base):
    return metric["kl"]<=min(.02,.8*base["kl"]) and metric["nll_excess"]<=.05


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    check()
    if args.check:
        print("joint and layer normal equations, K/V layout, ridge and causal support checked")
        return
    start=perf_counter()
    old=read(args.reference)
    if old[0]["revision"]!=REV or json.loads(args.panel.read_text())["seed"]!=76001:
        raise ValueError("different panel")
    docs={r["i"]:r for r in old if r["kind"]=="document"}
    controls={(r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    n=old[0]["prefix"]
    reason=None
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,prefix=n,keep=PREFIX+SUFFIX,early=PREFIX,late=SUFFIX,rank=RANK,
             train=PREFIX//2,seed=76001,torch=str(torch.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name())
        model,tok,source=load_ouro(args.ouro,args.device)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=2)):
            tick=perf_counter()
            doc=docs[i]
            if (name,offset,digest(cpu),cpu[n:].tolist())!=(doc["name"],doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different scored document")
            emit(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"],blocks=support(n))
            ids=cpu.to(args.device)
            rows,paid,visible,timing=paid_trace(model,source,ids,n,args.device)
            emit(kind="paid_trace",i=i,**timing)
            bank,_=prefill(model,source,ids[:n],len(ids),"musa_flash",1)
            teacher=decode_path(model,source,bank,ids,args.device)
            metrics={}
            def record(arm,lp):
                m=quality(lp,teacher,cpu[n:])
                emit(kind="arm",i=i,arm=arm,**m)
                metrics[arm]=m
                print(i,arm,round(m["kl"],5),round(m["nll_excess"],4),flush=True)
                return m
            if not agreement(record("native",teacher),controls[i,"native"]):
                reason="native control mismatch"
                break
            for l in range(24):
                for d,s in zip(bank.buffers[72+l],bank.buffers[48+l],strict=True):
                    d[:,:,:n-1].copy_(s[:,:,:n-1])
            if not agreement(record("three",decode_path(model,source,bank,ids,args.device)),controls[i,"three"]):
                reason="ordinary three control mismatch"
                break
            truth=[[x[0,:,PREFIX:n-SUFFIX].clone() for x in p] for p in bank.buffers[48:72]]
            rot=Rotary(model,source,visible[0][None,:1],n)
            at=perf_counter()
            traj=Trajectory(bank,paid,visible,rot,args.device)
            sync(args.device)
            fitted=perf_counter()
            traj.oracle_codes(bank,truth,rot)
            sync(args.device)
            emit(kind="basis",i=i,fit_and_global_prediction_s=fitted-at,oracle_s=perf_counter()-fitted,
                 anchor_energy=traj.energy)
            for arm in ("copy","true_missing","global_oracle","layer_oracle","global_single","global_pair","layer_single","layer_pair"):
                if arm in ("layer_single","layer_pair") and not qualifies(metrics["layer_oracle"],metrics["copy"]):
                    continue
                at=perf_counter()
                errors=traj.install(bank,paid,rows,truth,rot,arm)
                sync(args.device)
                emit(kind="installation",i=i,arm=arm,seconds=perf_counter()-at,
                     layer_kv_error_and_energy=errors)
                record(arm,decode_path(model,source,bank,ids,args.device))
            elapsed=perf_counter()-tick
            ok=any(qualifies(m,metrics["copy"]) for k,m in metrics.items() if k in
                   ("global_single","global_pair","layer_single","layer_pair"))
            if not i and (not ok or elapsed>155):
                reason="no paid predictor passes" if not ok else "first book time limit"
            emit(kind="document_complete",i=i,seconds=elapsed,paid_pass=ok,reason=reason)
            if reason:
                break
            del bank,paid,truth,visible,traj
            torch.musa.empty_cache()
        emit(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference"):
        p.add_argument(name,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
