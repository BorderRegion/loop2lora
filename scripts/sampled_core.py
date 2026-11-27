"""Native anchored branch observations and calibrated block-coordinate operations."""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

from future_step_model import document
from huginn_runtime import step


GROUPS, WIDTH, AXES = 55,96,12
RANK = GROUPS*AXES
HEADS, CELLS = 8,1536


@dataclass
class Branch:
    x: torch.Tensor
    pre: torch.Tensor
    response: torch.Tensor
    write: torch.Tensor


def modules(model):
    pairs = []
    for b in model.transformer.core_block:
        pairs.extend(((b.attn.Wqkv,b.attn.proj),(b.mlp.fc,b.mlp.proj)))
    return pairs


def observed(model,h,e,freq,t):
    inputs,outputs = [],[]
    def into(mod,args,y):
        inputs.append((args[0],y))
    def outof(mod,args,y):
        outputs.append((args[0],y))
    with ExitStack() as hooks:
        for a,b in modules(model):
            hooks.enter_context(a.register_forward_hook(into))
            hooks.enter_context(b.register_forward_hook(outof))
        result = step(model,h,e,freq,t)
    if len(inputs)!=8 or len(outputs)!=8:
        raise ValueError("Incorrect sandwich stages")
    return result,[Branch(x,p,c,w) for (x,p),(c,w) in zip(inputs,outputs,strict=True)]


def teacher(model,data,t,freq):
    h,b = observed(model,data[f"h{t-1}"],data["e"],freq,t)
    if not torch.equal(h,data[f"h{t}"]):
        raise ValueError(f"True four-bit state differs at depth {t}")
    return b


def sample_doc(root,rec,extra=()):
    fields = ("e","h4","h5","h6","h7","h8")+extra
    return {k:v.unsqueeze(0).to("musa") for k,v in document(root,rec,fields).items()}


def encode(x,basis):
    x = x.unflatten(-1,(GROUPS,WIDTH))
    return torch.einsum("...gd,gdr->...gr",x,basis).flatten(-2)


def decode(z,basis):
    z = z.unflatten(-1,(GROUPS,AXES))
    return torch.einsum("...gr,gdr->...gd",z,basis).flatten(-2)


def dual(basis):
    source = basis.cpu().double().numpy()
    inv = np.linalg.inv(source.transpose(0,2,1)@source)
    return torch.from_numpy((source@inv).astype(np.float32)).to(basis.device)


def axes(gram):
    eig,vec = np.linalg.eigh(gram.cpu().double().numpy())
    vec = vec[:,:,-AXES:][:,:,::-1].copy()
    signs = np.take_along_axis(vec,np.abs(vec).argmax(1,keepdims=True),axis=1)
    vec *= np.where(signs>=0,1.,-1.)
    energy = eig[:,-AXES:].sum()/eig.sum()
    return torch.from_numpy(vec.astype(np.float32)).bfloat16(),float(energy)


def indices(site,selected,device):
    index = selected.to(device)
    if site%2:
        return index
    return (index[:,None]*WIDTH+torch.arange(WIDTH,device=device)[None,:]).flatten()


def packed_input_rows(site,idx,total):
    return torch.cat([idx+j*total for j in range(2 if site%2 else 3)])


def column_map(weight,idx,output_dual):
    cols = weight.index_select(1,idx).T.contiguous().float()
    return encode(cols,output_dual).T.contiguous()
