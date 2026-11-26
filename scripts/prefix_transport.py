"""Recover paid prefix transitions and test early phase features for a two-pass shortcut."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from torch.nn import functional as F


ARMS=("endpoint","phase","state_product","phase_product")
PHASES=(5,11,17,23)


def features(d=2048):
    g=torch.Generator().manual_seed(6050)
    columns=torch.stack([torch.randperm(d,generator=g)[:256].sort().values for _ in PHASES])
    proj=torch.randn(d,1024,generator=g)/d**.5
    other=torch.randn(d,1024,generator=g)/d**.5
    return columns,proj,other


def norm_boundary(x,weight):
    return x/(x/weight).square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()


def rotate_half(x):
    a,b=x.chunk(2,dim=-1)
    return torch.cat((-b,a),dim=-1)


class Boundary:
    def __init__(self,path):
        conf=json.loads((path/"config.json").read_text())
        if conf["rope_scaling"] is not None or conf["num_attention_heads"]!=conf["num_key_value_heads"]:
            raise ValueError("unexpected cache geometry")
        self.width=conf["head_dim"]
        self.heads=conf["num_attention_heads"]
        self.freq=1/(conf["rope_theta"]**(torch.arange(0,self.width,2).float()/self.width))
        with safe_open(path/"model.safetensors",framework="pt",device="cpu") as f:
            self.key=f.get_tensor("model.layers.0.self_attn.k_proj.weight")
            self.value=f.get_tensor("model.layers.0.self_attn.v_proj.weight")
            self.layer=f.get_tensor("model.layers.0.input_layernorm.weight").float()
            self.final=f.get_tensor("model.norm.weight").float()
            self.head=f.get_tensor("lm_head.weight")
        if self.layer.abs().min()==0 or self.final.abs().min()==0:
            raise ValueError("noninvertible normalization scales")
        w=torch.cat((self.key,self.value)).float()
        gram=w.T@w
        gram.diagonal().add_(1e-7*gram.diagonal().mean())
        self.inverse=torch.cholesky_solve(w.T.contiguous(),torch.linalg.cholesky(gram)).T.contiguous()

    def angles(self,pos):
        phases=torch.outer(pos.float(),self.freq)
        both=torch.cat((phases,phases),dim=-1)[:,None]
        return both.cos().bfloat16(),both.sin().bfloat16()

    def precision_inverse(self,k,v,pos):
        c,s=self.angles(pos)
        c,s,y=c.float(),s.float(),k.float()
        mate=rotate_half(y)
        unrotated=(y*c-mate*s)/(c.square()+s.square())
        # K is rounded once in projection and again in the two rotary products and addition.
        noise_k=(unrotated.square()+2*(c.square()*y.square()+s.square()*mate.square())
                 +(c*s).square()*(unrotated.square()+rotate_half(unrotated).square()))
        variance=torch.cat((noise_k.flatten(1),v.float().flatten(1).square()),1).mean(0)
        scale=variance.clamp_min(1e-9).rsqrt()
        w=scale[:,None]*torch.cat((self.key,self.value)).float()
        gram=w.T@w
        gram.diagonal().add_(1e-6*gram.diagonal().mean())
        return scale[:,None]*torch.cholesky_solve(w.T.contiguous(),torch.linalg.cholesky(gram)).T

    def recover(self,k,v,pos,inverse=None):
        c,s=self.angles(pos)
        c,s,y=c.float(),s.float(),k.float()
        unrotated=(y*c-rotate_half(y)*s)/(c.square()+s.square())
        z=torch.cat((unrotated.flatten(1),v.float().flatten(1)),dim=-1)@(self.inverse if inverse is None else inverse)
        return norm_boundary(z/self.layer,self.final)

    def check(self):
        g=torch.Generator().manual_seed(7250)
        pos=torch.randint(32704,(64,),generator=g)
        h=norm_boundary(torch.randn(64,len(self.final),generator=g)*self.final,self.final).bfloat16()
        z=self.layer.bfloat16()*(h.float()*torch.rsqrt(h.float().square().mean(-1,keepdim=True)+1e-6)).bfloat16()
        k=F.linear(z,self.key).view(-1,self.heads,self.width)
        v=F.linear(z,self.value).view_as(k)
        c,s=self.angles(pos)
        recovered=self.recover(k*c+rotate_half(k)*s,v,pos)
        relative=((h.float()-recovered).square().sum()/h.float().square().sum()).item()
        if relative>=.002:
            raise ValueError(f"boundary inversion failed: {relative}")
        return relative


def rows(t,positions):
    return t[0].index_select(1,positions).transpose(0,1).contiguous()


def partition(i):
    g=torch.Generator().manual_seed(7050+i)
    train=torch.randperm(24576,generator=g)[:4096].sort().values
    return train,torch.randperm(4096,generator=g)[:512]+28608


def sample_data(book,snapshots,revision,boundary,columns,i,weighted):
    name=f"{revision}-{book['prefix_sha256']}-{book['capacity']}-4-bf16"
    cache=torch.load(snapshots/(name+".pt"),weights_only=True,mmap=True,map_location="cpu")
    if cache["key"]!=name or len(cache["buffers"])!=96:
        raise ValueError("invalid snapshot")
    train,test=partition(i)
    pos=torch.cat((train,test))
    states=[]
    for slot in (24,72):
        k,v=cache["buffers"][slot]
        inverse=None
        if weighted:
            cal=train[::16]
            inverse=boundary.precision_inverse(rows(k,cal),rows(v,cal),cal)
        states.append(boundary.recover(rows(k,pos),rows(v,pos),pos,inverse))
    phase=torch.cat([rows(cache["buffers"][l][1],pos).flatten(1)[:,cols] for l,cols in zip(PHASES,columns)],1)
    samples=(states[0],phase.float(),states[1])
    return train,test,tuple(t[:len(train)] for t in samples),tuple(t[len(train):] for t in samples)


def stats(x):
    return x.mean(0),x.std(0,unbiased=False).clamp_min(1e-5)


def extra(state,phase,arm,proj,other):
    if arm=="phase":
        return phase
    if arm=="state_product":
        return (state@proj)*(state@other)
    if arm=="phase_product":
        return (state@proj)*phase
    raise ValueError(arm)


def fit_bundle(train,proj,other):
    x,v,y=train
    xm,xs=stats(x)
    vm,vs=stats(v)
    xn,vn=(x-xm)/xs,(v-vm)/vs
    delta=y-x
    bias=delta.mean(0)
    target=delta-bias
    models={}
    for arm in ARMS:
        design=xn
        saved={}
        if arm!="endpoint":
            more=extra(xn,vn,arm,proj,other)
            em,es=stats(more)
            design=torch.cat((xn,(more-em)/es),1)
            saved.update(extra_mean=em,extra_scale=es)
        gram=design.T@design
        gram.diagonal().add_(.1*len(x))
        saved["weight"]=torch.cholesky_solve(design.T@target,torch.linalg.cholesky(gram)).contiguous()
        models[arm]=saved
    return dict(xmean=xm,xscale=xs,vmean=vm,vscale=vs,bias=bias,models=models)


def predict(arm,x,v,bundle,proj,other,final):
    b=bundle
    xn=(x-b["xmean"])/b["xscale"]
    m=b["models"][arm]
    design=xn
    if arm!="endpoint":
        vn=(v-b["vmean"])/b["vscale"]
        add=extra(xn,vn,arm,proj,other)
        design=torch.cat((xn,(add-m["extra_mean"])/m["extra_scale"]),dim=-1)
    result=x+b["bias"]+design@m["weight"]
    return norm_boundary(result,final)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(12)
    start=perf_counter()
    panel=json.loads(args.manifest.read_text())
    if panel["prefix"]!=32704 or len(panel["books"])!=2:
        raise ValueError("unexpected prefix panel")
    b=Boundary(args.ouro)
    error=b.check()
    cols,proj,other=features()
    args.models.mkdir(parents=True,exist_ok=True)
    bundles,tests={},{}
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=panel["revision"],torch=str(torch.__version__),seed=6050,
              train=4096,test=512,readout=64,phase_layers=PHASES,arms=ARMS,synthetic_relative_sse=error,
              weighted_cache_inverse=args.weighted)
        for i,book in enumerate(panel["books"]):
            tick=perf_counter()
            train_pos,test_pos,train,tests[i]=sample_data(book,args.snapshots,panel["revision"],b,cols,i,args.weighted)
            ready=perf_counter()
            bundles[i]=fit_bundle(train,proj,other)
            path=args.models/f"fit-{i}.pt"
            with path.open("xb") as f:
                torch.save(bundles[i],f)
            write(kind="fit",i=i,name=book["name"],prefix_sha256=book["prefix_sha256"],
                  train_positions=train_pos.tolist(),test_positions=test_pos.tolist(),load_seconds=ready-tick,
                  fit_seconds=perf_counter()-ready,model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print("fit prefix",i,round(perf_counter()-tick,1),flush=True)
        for i,(x,v,y) in tests.items():
            reference=F.linear(y[:64].bfloat16(),b.head).float().log_softmax(-1)
            for source in (i,1-i):
                for arm in (("identity",*ARMS) if source==i else ARMS):
                    pred=x if arm=="identity" else predict(arm,x,v,bundles[source],proj,other,b.final)
                    se=(y-pred).square().sum(1)
                    lp=F.linear(pred[:64].bfloat16(),b.head).float().log_softmax(-1)
                    kl=(reference.exp()*(reference-lp)).sum(1)
                    write(kind="validation",i=i,fit_book=source,arm=arm,squared_errors=se.tolist(),
                          readout_kl=kl.tolist(),top_matches=(reference.argmax(-1)==lp.argmax(-1)).tolist())
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","snapshots","manifest","models","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--weighted",action="store_true")
    main(p.parse_args())
