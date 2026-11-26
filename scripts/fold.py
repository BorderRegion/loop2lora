"""Calibrate and apply predictors of a single displacement across recurrent depth."""

import torch


def features(embeds, h2, h3, h4):
    return torch.stack((h4.float(), embeds.float(), h4.float() - h3.float(), h3.float() - h2.float()), dim=-2)


def fit_orbit(x, y, rank=64):
    # x: tokens x feature groups x channels. Everything is fitted on calibration articles.
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-5)
    bias = y.mean(0)
    target = y - bias
    secants = x[:, 2:].transpose(0, 1).reshape(2, -1)
    gram2 = secants @ secants.T
    scalar = torch.linalg.solve(gram2, secants @ y.flatten())
    standardized = ((x - mean) / scale).contiguous()
    by_channel = standardized.permute(2, 0, 1).contiguous()
    gram = by_channel.transpose(1, 2) @ by_channel / len(x)
    rhs = by_channel.transpose(1, 2) @ target.T.unsqueeze(-1) / len(x)
    diagonal = torch.linalg.solve(gram + 0.01 * torch.eye(x.shape[1]), rhs).squeeze(-1).T.contiguous()
    del by_channel
    flat = standardized.flatten(1)
    torch.manual_seed(261126)
    _, _, vec = torch.pca_lowrank(target, q=min(rank + 16, min(target.shape)), center=False, niter=3)
    basis = vec[:, :rank].contiguous()
    dual = flat @ flat.T
    ridge = 0.05 * dual.diagonal().mean()
    dual.diagonal().add_(ridge)
    coeff = flat.T @ torch.linalg.solve(dual, target @ basis)
    return dict(mean=mean, scale=scale, bias=bias, scalar=scalar, diagonal=diagonal, basis=basis, coeff=coeff)


def predict_displacement(arm, x, params, truth=None):
    bias = params["bias"]
    if arm == "secant":
        return x[..., 2, :] * params["scalar"][0] + x[..., 3, :] * params["scalar"][1]
    if arm == "oracle64":
        return ((truth - bias) @ params["basis"]) @ params["basis"].T + bias
    z = (x - params["mean"]) / params["scale"]
    if arm == "diagonal":
        return (z * params["diagonal"]).sum(-2) + bias
    if arm == "rank64":
        return (z.flatten(-2) @ params["coeff"]) @ params["basis"].T + bias
    raise ValueError(arm)
