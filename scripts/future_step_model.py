"""A full-width latent update that can read codes written by strictly earlier tokens."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from candidate_branch_capture import unpack
from logit_direction import digest


HEADS, GROUP, CODE, GLOBAL = 55, 96, 16, 256
WIDTH = HEADS * GROUP
OBJECTIVES = ("self_end", "past_end", "self_future", "past_future")


def features(e, h3, h4):
    def norm(x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True).clamp_min(1e-12))).to(h4.dtype)
    branches = [norm(v).unflatten(-1, (HEADS, GROUP)) for v in (h4, e, h4.float()-h3.float())]
    return torch.cat(branches, -1), branches[0].flatten(-2)


def grouped(x, weight):
    return torch.einsum("bthc,hco->btho", x, weight.to(x.dtype))


def linear(module, x):
    return F.linear(x, module.weight.to(x.dtype))


class CoarseStep(nn.Module):
    def __init__(self):
        super().__init__()
        self.current = nn.Parameter(torch.zeros(HEADS, 3*GROUP, GROUP))
        self.bias = nn.Parameter(torch.zeros(HEADS, GROUP))
        self.gate = nn.Parameter(torch.zeros_like(self.current))
        self.encoder = nn.Linear(3*WIDTH, GLOBAL, bias=False)
        self.decoder = nn.Linear(GLOBAL, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, HEADS*CODE, bias=False)
        self.write = nn.Linear(HEADS*CODE, WIDTH, bias=False)
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.write.weight)
        self.register_buffer("scale", torch.ones(()))

    def forward(self, e, h3, h4, prob, source):
        x, normalized = features(e, h3, h4)
        current = (grouped(x, self.current) + self.bias.to(x.dtype)).flatten(-2)
        local = linear(self.decoder, F.silu(linear(self.encoder, x.flatten(-2))))
        v = linear(self.value, normalized).unflatten(-1, (HEADS, CODE)).transpose(1, 2).contiguous()
        if source == "self":
            context = prob.sum(-1, keepdim=True) * v
        else:
            if source == "shift":
                v = torch.cat((torch.zeros_like(v[:, :, :1]), v[:, :, :-1]), dim=2)
            elif source != "past":
                raise ValueError(f"Unknown history source {source}")
            context = prob @ v
        write = linear(self.write, context.transpose(1, 2).contiguous().flatten(-2))
        gate = 2. * grouped(x, self.gate).flatten(-2).float().sigmoid()
        delta = current.float() + local.float() + gate * write.float()
        return (h4.float() + self.scale.to(h4.dtype).float() * delta).to(h4.dtype)

    def packed_state(self):
        return {k: t.detach().bfloat16().cpu() for k, t in self.state_dict().items()}


def document(root, record, fields):
    path = Path(root) / record["file"]
    if digest(path) != record["sha"]:
        raise ValueError(f"Corrupted true continuation {path}")
    with np.load(path, allow_pickle=False) as f:
        return {k: torch.from_numpy(f[k].astype(np.int64)) if k == "label" else unpack(f[k], "cpu")
                for k in fields}


@torch.no_grad()
def initialize_current(net, data):
    h, p = HEADS, 3*GROUP
    device = data["e"].device
    gram = torch.zeros((h, p, p), device=device)
    cross = torch.zeros((h, p, GROUP), device=device)
    sx = torch.zeros((h, p), device=device)
    sy = torch.zeros((h, GROUP), device=device)
    energy = torch.zeros((), device=device)
    n = data["e"].shape[0] * data["e"].shape[1]
    for start in range(0, len(data["e"]), 4):
        sl = slice(start, start+4)
        x, _ = features(data["e"][sl], data["h3"][sl], data["h4"][sl])
        x = x.permute(2, 0, 1, 3).reshape(h, -1, p).float()
        y = (data["h6"][sl].float()-data["h4"][sl].float()).unflatten(-1, (h, GROUP))
        y = y.permute(2, 0, 1, 3).reshape(h, -1, GROUP)
        gram += x.transpose(1, 2) @ x
        cross += x.transpose(1, 2) @ y
        sx += x.sum(1)
        sy += y.sum(1)
        energy += y.square().sum()
    scale = float((energy / (n*WIDTH)).sqrt())
    xx, xy, mx, my = [v.cpu().double().numpy()/n for v in (gram, cross, sx, sy)]
    xx -= mx[:, :, None] * mx[:, None, :]
    xy -= mx[:, :, None] * my[:, None, :]
    ridge = .03 * np.trace(xx, axis1=1, axis2=2) / p
    xx += ridge[:, None, None] * np.eye(p)
    weights = np.linalg.solve(xx, xy/scale)
    bias = my/scale - np.einsum("hp,hpc->hc", mx, weights)
    net.scale.fill_(float(torch.tensor(scale).bfloat16()))
    net.current.copy_(torch.from_numpy(weights))
    net.bias.copy_(torch.from_numpy(bias))
    return dict(scale=scale, ridge_range=[float(ridge.min()), float(ridge.max())],
                max_normal_equation_relative=float(np.linalg.norm(xx@weights - xy/scale) / np.linalg.norm(xy/scale)))
