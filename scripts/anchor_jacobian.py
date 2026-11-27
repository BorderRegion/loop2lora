"""Matrix-free full-prefix linearization and a one-direction measurement during a real loop."""

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module

import torch
from torch.nn import functional as F


def norm_action(module, x, dx):
    x = x.float()
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + module.eps)
    radial = (x * dx).mean(-1, keepdim=True) * inv.square()
    return module.weight.float() * inv * (dx - x * radial)


def project(module, value, direction):
    if direction is None:
        return module(value), None
    if module.bias is not None:
        raise ValueError("Expected the pinned bias-free dense projections")
    pair = torch.cat((value, direction.to(value.dtype)), dim=0)
    return module(pair).chunk(2, dim=0)


def heads(module, packed, freq, rotate, with_bias):
    q, k, v = [a.unflatten(-1,(-1,module.head_dim)) for a in packed.split(module.chunks,dim=-1)]
    if with_bias and module.config.qk_bias:
        qb, kb = module.qk_bias.split(1,dim=0)
        q, k = q+qb, k+kb
    q, k = rotate(q,k,freq)
    return q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)


def probabilities(q, k):
    n = q.shape[-2]
    score = (q.float() @ k.float().transpose(-1,-2)) * q.shape[-1]**-.5
    mask = torch.ones(n,n,device=q.device,dtype=torch.bool).triu(1)
    return score.masked_fill(mask,-torch.inf).softmax(-1)


def attention_action(q, k, v, p, dq, dk, dv):
    delta = dq.float() @ k.float().transpose(-1,-2) + q.float() @ dk.float().transpose(-1,-2)
    delta = delta * q.shape[-1]**-.5
    dp = p * (delta - (p*delta).sum(-1,keepdim=True))
    return (p @ dv.float() + dp @ v.float()).transpose(1,2).flatten(2)


def gate_action(gate, value, direction):
    dg, dv = direction.float().chunk(2,dim=-1)
    g, v = gate.float(), value.float()
    sig = g.sigmoid()
    return (sig*(1+g*(1-sig))*v)*dg + (g*sig)*dv


@dataclass
class LayerPoint:
    inp: torch.Tensor
    after_attn: torch.Tensor
    residual: torch.Tensor
    after_mlp: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    probabilities: torch.Tensor
    gate: torch.Tensor
    value: torch.Tensor


class LocalCore:
    def __init__(self, model, smooth):
        self.adapter = model.transformer.adapter
        self.blocks = model.transformer.core_block
        self.rotate = import_module(type(model).__module__).apply_rotary_emb_complex_like
        self.smooth = smooth
        if smooth:
            self.adapter = deepcopy(self.adapter).float()
            self.blocks = deepcopy(self.blocks).float()

    def at(self, h, e, freq, probe=None, save=False):
        """Evaluate the primal. Each learned projection accepts both lanes in one call."""
        x = torch.cat((h,e),dim=-1)
        direction = None if probe is None else torch.cat((probe,torch.zeros_like(probe)),dim=-1)
        x, dx = project(self.adapter,x,direction)
        tape = []
        for block in self.blocks:
            attn = block.attn
            normed = block.norm_1(x)
            nx = None if dx is None else norm_action(block.norm_1,x,dx.float())
            qkv, packed_direction = project(attn.Wqkv,normed,nx)
            q,k,v = heads(attn,qkv,freq,self.rotate,True)
            p = probabilities(q,k)
            if self.smooth:
                output = p @ v
            else:
                output = F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True)
            da = None
            if packed_direction is not None:
                dq,dk,dv = heads(attn,packed_direction,freq,self.rotate,False)
                da = attention_action(q,k,v,p,dq,dk,dv)
            write, dwrite = project(attn.proj,output.transpose(1,2).flatten(2),da)
            after_attn = x+write
            residual = block.norm_2(after_attn)
            dres = None if dx is None else norm_action(block.norm_2,after_attn,dx.float()+dwrite.float())
            normed = block.norm_3(residual)
            dn = None if dres is None else norm_action(block.norm_3,residual,dres)
            packed, dpacked = project(block.mlp.fc,normed,dn)
            g,vv = packed.chunk(2,dim=-1)
            activation = block.mlp.nonlin(g)*vv
            dactivation = None if dpacked is None else gate_action(g,vv,dpacked)
            write, dwrite = project(block.mlp.proj,activation,dactivation)
            after_mlp = residual+write
            if save:
                tape.append(LayerPoint(x,after_attn,residual,after_mlp,q,k,v,p,g,vv))
            x = block.norm_4(after_mlp)
            dx = None if dres is None else norm_action(block.norm_4,after_mlp,dres+dwrite.float())
        return x, dx, tape

    def apply(self, tape, direction, freq):
        """Apply the full FP32 causal Jacobian at a saved operating point."""
        if not self.smooth or len(tape)!=len(self.blocks):
            raise ValueError("A smooth anchor at every physical layer is required")
        dx = self.adapter(torch.cat((direction,torch.zeros_like(direction)),dim=-1))
        for b, at in zip(self.blocks,tape,strict=True):
            qkv = b.attn.Wqkv(norm_action(b.norm_1,at.inp,dx))
            dq,dk,dv = heads(b.attn,qkv,freq,self.rotate,False)
            da = attention_action(at.q,at.k,at.v,at.probabilities,dq,dk,dv)
            dx = norm_action(b.norm_2,at.after_attn,dx+b.attn.proj(da))
            gate = b.mlp.fc(norm_action(b.norm_3,at.residual,dx))
            dx = norm_action(b.norm_4,at.after_mlp,dx+b.mlp.proj(gate_action(at.gate,at.value,gate)))
        return dx


def folded_direction(h4, h5, s, y):
    """Fold three applications of the per-token rank-one map, and check its expansion."""
    d = h5.float()-h4.float()
    energy = s.square().sum(-1,keepdim=True)
    safe_energy = torch.where(energy>0,energy,torch.ones_like(energy))
    a = (s*d).sum(-1,keepdim=True)/safe_energy
    lam = (s*y).sum(-1,keepdim=True)/safe_energy
    closed = h5.float() + a*(1+lam+lam.square())*y
    current = d
    rolled = h5.float()
    for _ in range(3):
        current = y * ((s*current).sum(-1,keepdim=True)/safe_energy)
        rolled = rolled+current
    error = relative(closed-rolled,closed)
    return closed, error, a*y


def relative(error, reference):
    return float(error.float().norm()/reference.float().norm().clamp_min(1e-12))
