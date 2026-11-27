"""Condition a reversible coordinate system on a token's fixed Prelude and fold its depth."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from future_step_model import GROUP, HEADS, WIDTH, grouped


HALF = GROUP//2


class Shear(nn.Module):
    def __init__(self, index):
        super().__init__()
        order = np.random.default_rng(202300+index).permutation(WIDTH)
        self.register_buffer("perm", torch.tensor(order), persistent=False)
        self.register_buffer("restore", torch.tensor(np.argsort(order)), persistent=False)
        self.w1 = nn.Parameter(torch.empty(HEADS,GROUP,HALF))
        self.b1 = nn.Parameter(torch.zeros(HEADS,HALF))
        self.w2 = nn.Parameter(torch.zeros(HEADS,HALF,HALF))
        self.b2 = nn.Parameter(torch.zeros(HEADS,HALF))
        nn.init.normal_(self.w1, std=GROUP**-.5)

    def arrange(self, x):
        return x.index_select(-1,self.perm).unflatten(-1,(HEADS,GROUP))

    def forward(self, x, context, inverse):
        left, right = self.arrange(x).split(HALF, dim=-1)
        cond = torch.cat((left.to(torch.bfloat16),context),-1)
        inner = F.silu(grouped(cond,self.w1)+self.b1.to(cond.dtype))
        shift = (grouped(inner,self.w2)+self.b2.to(cond.dtype)).float()
        right = right-shift if inverse else right+shift
        return torch.cat((left,right),-1).flatten(-2).index_select(-1,self.restore)


def polynomial(a, k):
    if k not in (1,2,3):
        raise ValueError(f"Unregistered horizon {k}")
    result = a
    for _ in range(1,k):
        result = a+torch.bmm(result,a)
    return result


def act(delta, matrix):
    return grouped(delta.unflatten(-1,(HEADS,GROUP)).to(torch.bfloat16),matrix).flatten(-2).float()


class DepthCoordinates(nn.Module):
    def __init__(self, arm, scale):
        super().__init__()
        self.arm = arm
        self.scale = float(scale)
        count = 3 if arm=="direct" else 1
        self.operator = nn.Parameter(torch.zeros(count,HEADS,GROUP,GROUP))
        self.shears = nn.ModuleList(Shear(i) for i in range(4)) if arm!="ridge" else nn.ModuleList()

    def contexts(self, e):
        v = e.float()
        v = (v*torch.rsqrt(v.square().mean(-1,keepdim=True).clamp_min(1e-12))).bfloat16()
        return [layer.arrange(v)[...,:HALF] for layer in self.shears]

    def encode(self, h, contexts):
        z = h.float()/self.scale
        for layer, ctx in zip(self.shears,contexts,strict=True):
            z = layer(z,ctx,False)
        return z

    def decode(self, z, contexts):
        for i in reversed(range(len(self.shears))):
            z = self.shears[i](z,contexts[i],True)
        return (z*self.scale).bfloat16()

    def matrix(self, k):
        if self.arm=="direct":
            return self.operator[k-1].bfloat16()
        return polynomial(self.operator[0].bfloat16().float(),k).bfloat16()

    def anchors(self, e, before, now):
        contexts = self.contexts(e)
        z1,z2 = self.encode(torch.cat((before,now)),[torch.cat((c,c)) for c in contexts]).chunk(2)
        return contexts,z2,z2-z1

    def predict(self, anchors, matrix, donor=False):
        contexts, now, delta = anchors
        if donor:
            other = torch.cat((torch.zeros_like(delta[:,:1]),delta[:,:-1]),dim=1)
            delta = other * (delta.norm(dim=-1,keepdim=True)/other.norm(dim=-1,keepdim=True).clamp_min(1e-12))
        return self.decode(now+act(delta,matrix),contexts)

    def forward(self, e, before, now, k):
        return self.predict(self.anchors(e,before,now),self.matrix(k))

    def packed_weights(self):
        return {k:v.detach().bfloat16().cpu().clone() for k,v in self.named_parameters()}


@torch.no_grad()
def calibrate(data):
    device = data["h5"].device
    gram = torch.zeros(HEADS,GROUP,GROUP,device=device)
    cross = torch.zeros_like(gram)
    energy = torch.zeros((),device=device)
    for start in range(0,len(data["h5"]),4):
        sl = slice(start,start+4)
        h = [data[f"h{d}"][sl].float() for d in range(4,9)]
        energy += h[1].square().sum()
        change = [(b-a).unflatten(-1,(HEADS,GROUP)).permute(2,0,1,3).reshape(HEADS,-1,GROUP)
                  for a,b in zip(h[:-1],h[1:],strict=True)]
        for x,y in zip(change[:-1],change[1:],strict=True):
            gram += torch.bmm(x.transpose(1,2),x)
            cross += torch.bmm(x.transpose(1,2),y)
    xx, xy = [v.cpu().double().numpy() for v in (gram,cross)]
    lam = np.maximum(.03*np.trace(xx,axis1=1,axis2=2)/GROUP,1e-12)
    xx += lam[:,None,None]*np.eye(GROUP)
    solved = np.linalg.solve(xx,xy)
    scale = float((energy/data["h5"].numel()).sqrt())
    info = dict(scale=scale,ridge=[float(lam.min()),float(lam.max())],
                normal_equation_relative=float(np.linalg.norm(xx@solved-xy)/np.linalg.norm(xy)))
    return torch.from_numpy(solved).to(device=device,dtype=torch.bfloat16),info
