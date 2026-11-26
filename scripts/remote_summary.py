"""Test whether a dense anchor can correct subsequent causal far-attention summaries."""

import argparse
import math
from pathlib import Path

import torch

from attention_partitions import Capture, combine, main, region
from request_budget import fused


def centroid_read(q, k, v, positions, scaling):
    heads,n,size = k.shape
    groups = n//256
    def means(x):
        m = x[:,:groups*256].reshape(heads, groups, 256, size).mean(2, dtype=torch.float32)
        m[:,0] = x[:,16:256].mean(1,dtype=torch.float32)
        return m

    mk,mv = means(k),means(v)
    scores = (q.float() @ mk.transpose(1,2))*scaling + math.log(256)
    scores[:,:,0] += math.log(240/256)
    valid = torch.arange(groups,device=k.device) < (positions//256)[:,None]
    scores.masked_fill_(~valid, -torch.inf)
    return scores.logsumexp(-1), scores.softmax(-1) @ mv


def directions(heads, size, rank, device):
    rng = torch.Generator().manual_seed(75001)
    gaussian = torch.randn(heads,size,rank,generator=rng)
    orthogonal,upper = torch.linalg.qr(gaussian,mode="reduced")
    orthogonal *= upper.diagonal(dim1=-2,dim2=-1).sign()[:,None]
    lengths = torch.randn(heads,size,rank,generator=rng).norm(dim=1,keepdim=True)
    return (orthogonal*lengths).to(device)


def feature_read(q, k, v, stops, omega, scaling):
    def features(x):
        x = x.float()*math.sqrt(scaling)
        return x @ omega - .5*x.square().sum(-1,keepdim=True)

    lk,lq = features(k),features(q)
    heads,_,rank = lk.shape
    size = v.shape[-1]
    maximum = lk.new_full((heads,rank),-torch.inf)
    total = lk.new_zeros((heads,rank))
    weighted = lk.new_zeros((heads,rank,size))
    normalizers,contents = [],[]
    begin = 16
    for j,end in enumerate(stops):
        if end>begin:
            segment = lk[:,begin:end]
            new_max = torch.maximum(maximum,segment.amax(1))
            rescale = (maximum-new_max).exp()
            values = (segment-new_max[:,None]).exp()
            total = rescale*total + values.sum(1)
            weighted = rescale[:,:,None]*weighted + values.transpose(1,2) @ v[:,begin:end].float()
            maximum = new_max
            begin = end
        log_terms = lq[:,j]+maximum+total.log()
        log_z = log_terms.logsumexp(1)-math.log(rank)
        coefficients = log_terms.softmax(1)/total
        mu = (coefficients[:,None] @ weighted).squeeze(1)
        normalizers.append(log_z)
        contents.append(mu)
    return torch.stack(normalizers,1),torch.stack(contents,1)


class SummaryCapture(Capture):
    checks = ("native","exact")

    def __init__(self, model, geom, write, book):
        super().__init__(model, geom, write, book)
        self.stops = ((geom.rows//256)*256).tolist()
        self.omega = directions(16,128,64,geom.rows.device)
        self.write(kind="features",i=book,rank=64,centroid_size=256,seed=75001)

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        output = fused(module,q,k,v,mask,scaling,**kwargs)
        depth,layer = divmod(self.calls,24)
        self.calls += 1
        if layer!=module.layer_idx or self.pending is not None:
            raise ValueError("unexpected attention callback")
        geom = self.geom
        selected = q[0,:,geom.rows]
        scores = ((selected @ k[0].transpose(-1,-2))*scaling).float()
        values = v[0].float()
        local = region(scores,values,geom.local)
        far = region(scores,values,geom.far)
        full = output[0][0,geom.rows].transpose(0,1).float()
        sketches = dict(centroid=centroid_read(selected,k[0],v[0],geom.rows,scaling),
                        features=feature_read(selected,k[0],v[0],self.stops,self.omega,scaling))
        if not depth:
            self.previous[layer] = dict(local=local,far=far,full=full,sketches=sketches)
            self.pending = (depth,layer,{})
            return output
        old = self.previous[layer]
        metrics = dict(native=full,exact=combine(local,far)[1],local=local[1],frozen=combine(local,old["far"])[1])
        for name,(z,mu) in sketches.items():
            z0,mu0 = old["sketches"][name]
            adjusted_z = z + (old["far"][0] - z0)
            adjusted_mu = mu + (old["far"][1] - mu0)
            raw = combine(local,(z,mu))[1]
            terms = dict(raw=raw,add=raw+(old["full"]-combine(old["local"],(z0,mu0))[1]),
                         mass=combine(local,(adjusted_z,mu))[1],content=combine(local,(z,adjusted_mu))[1],
                         both=combine(local,(adjusted_z,adjusted_mu))[1],
                         true_mass=combine(local,(far[0],adjusted_mu))[1],
                         true_content=combine(local,(adjusted_z,far[1]))[1])
            metrics.update({name+"_"+a:x for a,x in terms.items()})
        self.pending = (depth,layer,metrics)
        return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args(),capture_class=SummaryCapture,first_limit=65)
