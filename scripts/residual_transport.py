"""Measure native residual writes and transport them through Huginn's shared state adapter."""

from contextlib import ExitStack
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from antithetic_loop_capture import head_input
from huginn_runtime import initial, step


def norm(x):
    return float(x.float().norm())


def fingerprint(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256(data).hexdigest()


def traced(model, state, e, freq, t):
    writes, norm_inputs = [], []
    blocks = model.transformer.core_block
    with ExitStack() as hooks:
        def write(mod,inputs,out):
            writes.append(out)
        def before(mod,inputs):
            norm_inputs.append((mod,inputs[0]))
        for block in blocks:
            for branch,post in ((block.attn,block.norm_2),(block.mlp,block.norm_4)):
                hooks.enter_context(branch.register_forward_hook(write))
                hooks.enter_context(post.register_forward_pre_hook(before))
        out = step(model,state,e,freq,t)
    if len(writes)!=8 or len(norm_inputs)!=8:
        raise ValueError("Pinned post-normalization topology changed")
    a, f = torch.zeros_like(state,dtype=torch.float32),torch.zeros_like(state,dtype=torch.float32)
    s = torch.ones_like(a[...,:1])
    for j,(w,(post,x)) in enumerate(zip(writes,norm_inputs,strict=True)):
        inv = torch.rsqrt(x.float().square().mean(-1,keepdim=True)+post.eps)
        g = post.weight.float()*inv
        a = (a+w.float())*g if j%2==0 else a*g
        f = (f+w.float())*g if j%2 else f*g
        s = s*inv
    return dict(h=out,a=a,f=f,s=s,mlp=writes[1::2])


def at_anchors(model, data, seed, freq):
    e = data["e"]
    h = initial(model,e,seed)
    for t in (1,2,3):
        h = step(model,h,e,freq,t)
    fourth = traced(model,h,e,freq,4)
    fifth = traced(model,fourth["h"],e,freq,5)
    if any(not torch.equal(point["h"],data[f"h{t}"]) for t,point in ((4,fourth),(5,fifth))):
        raise ValueError("Fourth or fifth native state differs from E202")
    x = dict(h5=fifth["h"],d=(fifth["h"].float()-fourth["h"].float()).bfloat16(),s=fifth["s"],
             da=(fifth["a"]-fourth["a"]).bfloat16(),df=(fifth["f"]-fourth["f"]).bfloat16())
    return fifth,x


class Transport:
    def __init__(self,model,centers):
        adapter = model.transformer.adapter
        self.width = adapter.weight.shape[0]
        if adapter.bias is not None or adapter.weight.shape[1]!=2*self.width:
            raise ValueError("Unexpected input adapter")
        device = adapter.weight.device
        diag = torch.ones(self.width,device=device)
        for block in model.transformer.core_block:
            diag *= block.norm_2.weight.float()*block.norm_4.weight.float()
        self.centers = torch.tensor(centers,dtype=torch.float32,device=device)
        self.pivot = float(np.median(centers))
        self.m = (self.pivot*diag[:,None])*adapter.weight[:,:self.width].float()
        self.injection = (self.pivot*diag[:,None])*adapter.weight[:,self.width:].float()
        self.sign = torch.tensor(np.random.default_rng(20301).choice([-1.,1.],self.width),device=device,dtype=torch.float32)
        mm = self.m@self.m
        mmm = mm@self.m
        ident = torch.eye(self.width,device=device)
        self.banks = []
        for c in centers:
            a = float(c)/self.pivot
            p = (a*self.m+(a*a)*mm+(a**3)*mmm).bfloat16()
            q = (3*ident+(2*a)*self.m+(a*a)*mm).bfloat16()
            self.banks.append((p,q))

    def ids(self,s):
        return (s.flatten()[:,None]-self.centers).abs().argmin(-1)

    def action(self,v,s):
        return F.linear(v.float(),self.m)*(s/self.pivot)

    def table(self,v,ids,which,arm):
        if arm=="sources":
            return torch.zeros_like(v,dtype=torch.float32) if which==0 else 3*v.float()
        shape = v.shape
        x = v.reshape(-1,self.width)
        if arm=="sign":
            x = x*self.sign
        out = torch.empty_like(x,dtype=torch.bfloat16)
        for index,bank in enumerate(self.banks):
            at = torch.nonzero(ids==index).flatten()
            if len(at):
                y = F.linear(x.index_select(0,at).bfloat16(),bank[which])
                out.index_copy_(0,at,y)
        y = out.float()
        return (y*self.sign if arm=="sign" else y).reshape(shape)

    def base(self,x,arm):
        return x["h5"].float()+self.table(x["d"],x["ids"],0,arm)

    def candidate(self,x,arm,coeff,base):
        source = coeff[0]*x["da"].float()+coeff[1]*x["df"].float()
        return (base+self.table(source,x["ids"],1,arm)).bfloat16()

    def decompose(self,e,previous,point):
        # Each individual residual write has already been propagated by its recorded suffix gains.
        free = (F.linear(previous.float(),self.m)+F.linear(e.float(),self.injection))*(point["s"]/self.pivot)
        remainder = point["h"].float()-free-point["a"]-point["f"]
        return free,remainder


def scores(model,h,freq,at=None):
    z = head_input(model,h,freq)[0]
    return model.lm_head(z if at is None else z[at]).float()


def live_attention(model,fifth,e,freq):
    h = fifth["h"]
    result = {}
    with ExitStack() as hooks:
        for block,old in zip(model.transformer.core_block,fifth["mlp"],strict=True):
            hooks.enter_context(patch.object(block.mlp,"forward",lambda x, value=old:value))
        for t in (6,7,8):
            h = step(model,h,e,freq,t)
            result[t] = h
    return result
