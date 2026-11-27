"""Transport a token's measured loop increment to its predecessor's value-cache row."""

from contextlib import contextmanager
from math import sqrt
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from antithetic_loop_capture import head_input
from decode import ContiguousKV
from huginn_runtime import step


ARMS = ("edge_delta", "aligned_delta", "edge_value")
HEADS, DIM, LAYERS = 55, 96, 4


class Transfer(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(LAYERS, HEADS, DIM, device=device))
        self.bias = nn.Parameter(torch.zeros(3, LAYERS, HEADS, device=device))

    def packed(self):
        return {name: value.detach().bfloat16().cpu() for name, value in self.state_dict().items()}

    def amount(self, v, previous, depth, layer, arm):
        change = v.float()-previous.float()
        scale = change.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        w = self.weight[layer].to(v.dtype).float()[None, :, None, :]
        b = self.bias[depth-2,layer].to(v.dtype).float()[None, :, None, None]
        gate = ((change/scale*w).sum(-1, keepdim=True)/sqrt(DIM)+b).tanh()
        payload = change
        if arm == "edge_value":
            norm = v.float().square().mean(-1, keepdim=True).add(1e-6).sqrt()
            payload = v.float() * (change.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()/norm)
        return gate*payload


def stored_rows(v, transfer, arm):
    """Newest value for each query's diagonal, then finalized values for strict history."""
    if arm == "aligned_delta":
        own = (v.float()+transfer).to(v.dtype)
        return own, own
    own = (v.float()-transfer).to(v.dtype)
    revised = (own[:, :, :-1].float()+transfer[:, :, 1:]).to(v.dtype)
    return own, torch.cat((revised,own[:, :, -1:]),dim=2)


def read_rows(q, k, v, own, past, native):
    # Form the strict-past correction before multiplication, so future data never reaches the diagonal.
    length = q.shape[2]
    scores = q.float() @ k.float().transpose(-1,-2) / sqrt(DIM)
    future = torch.ones(length,length,device=q.device,dtype=torch.bool).triu(1)
    prob = scores.masked_fill(future,-torch.inf).softmax(-1)
    diagonal = prob.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
    correction = prob.tril(-1) @ (past.float()-v.float()) + diagonal*(own.float()-v.float())
    original = native(q,k,v,dropout_p=0.,is_causal=True)
    return (original.float()+correction).to(q.dtype), correction


def trajectory(model, net, arm, h, e, gains, audit=None):
    freq = model.freqs_cis[:, :e.shape[1]]
    previous = [None]*LAYERS
    native = F.scaled_dot_product_attention
    for depth, gain in enumerate(gains,1):
        layer = 0
        def attention(q,k,v,*args,**kwargs):
            nonlocal layer
            idx = layer
            layer += 1
            old, previous[idx] = previous[idx], v
            if depth == 1 or arm == "base":
                return native(q,k,v,*args,**kwargs)
            raw = net.amount(v,old,depth,idx,arm)
            update = torch.cat((torch.zeros_like(raw[:, :, :1]),raw[:, :, 1:]),dim=2)
            own, past = stored_rows(v,update,arm)
            y, correction = read_rows(q,k,v,own,past,native)
            if audit is not None:
                audit(q,k,v,old,update,own,past,correction,y,depth,idx)
            return y
        with patch.object(F,"scaled_dot_product_attention",attention):
            h = step(model,h,e*gain,freq,depth)
        if layer!=LAYERS:
            raise ValueError("Unexpected Core attention layout")
    return head_input(model,h,freq)


class TransferCache(ContiguousKV):
    """One persistent KV row per position and stage; patch a row when its successor arrives."""
    def __init__(self, capacity, net, arm, prelude):
        super().__init__(capacity)
        self.net, self.arm, self.prelude = net, arm, prelude
        self.current_raw = {}
        self.rewrites = 0

    def update(self, key, value, idx):
        slot = int(idx)
        if slot<self.prelude or self.arm=="base":
            return super().update(key,value,idx)
        if value.shape[2]!=1:
            raise ValueError("The streaming cache writer consumes one new token")
        depth0, layer = divmod(slot-self.prelude,LAYERS)
        previous = self.current_raw.get(layer)
        self.current_raw[layer] = value
        if depth0:
            update = self.net.amount(value,previous,depth0+1,layer,self.arm)
            if self.start==0:
                update = torch.zeros_like(update)
            if self.arm=="aligned_delta":
                value = (value.float()+update).to(value.dtype)
            else:
                if self.start:
                    row = self.tensors[slot][1][:,:,self.start-1:self.start]
                    row.copy_((row.float()+update).to(row.dtype))
                    self.rewrites += 1
                value = (value.float()-update).to(value.dtype)
        return super().update(key,value,idx)


def stream(model, net, arm, h, e, gains):
    cache = TransferCache(e.shape[1],net,arm,len(model.transformer.prelude))
    output = []
    for pos in range(e.shape[1]):
        cache.begin(1)
        state, embed = h[:,pos:pos+1], e[:,pos:pos+1]
        freq = model.freqs_cis[:,pos:pos+1]
        for depth,gain in enumerate(gains,1):
            state = step(model,state,embed*gain,freq,depth,cache)
        index = torch.tensor([pos],device=e.device)
        logits = model.predict_from_latents(state,cache_position=index,past_key_values=cache).logits[:, -1]
        output.append(logits.float())
    return torch.stack(output,dim=1), cache


@contextmanager
def fixed_model(args):
    from candidate_margins import FourBit
    from huginn_runtime import load_model
    from merged_frontier import MergedWeights
    model, _ = load_model(args.assets/"huginn","musa")
    model.requires_grad_(False)
    merged = MergedWeights(model,args.checkpoint)
    with merged.apply():
        quant = FourBit(model)
        with quant.apply():
            yield model
