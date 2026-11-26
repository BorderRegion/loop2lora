"""Freeze first-pass sparse support and compare current remote moments to residual sharing."""

import argparse
from pathlib import Path

import torch

from attention_partitions import Capture, combine, main, region
from request_budget import fused


def statistics(scores,values,local,far,selected):
    local_state=region(scores,values,local)
    sample=region(scores,values,selected)
    remote=region(scores,values,far)
    unseen=region(scores,values,far & ~selected)
    visited=combine(local_state,sample)
    return dict(local=local_state,sample=sample,remote=remote,unseen=unseen,
                visited=visited,full=combine(visited,unseen))


def estimates(anchor,current):
    visited=current["visited"][1]
    full_old=anchor["full"]
    visited_old=anchor["visited"]
    # Evaluate both weights directly to avoid subtracting nearly equal probabilities.
    visited_weight=(visited_old[0]-full_old[0]).exp()[...,None]
    unseen_weight=(anchor["unseen"][0]-full_old[0]).exp()[...,None]
    sample=current["sample"]
    remote_log=sample[0]+(anchor["remote"][0]-anchor["sample"][0])
    shifted_value=sample[1]+(anchor["remote"][1]-anchor["sample"][1])
    return dict(sparse=visited,
                ditfast=visited+(full_old[1]-visited_old[1]),
                rettention=visited_weight*visited+unseen_weight*anchor["unseen"][1],
                mass=combine(current["local"],(remote_log,sample[1]))[1],
                moments=combine(current["local"],(remote_log,shifted_value))[1],
                reconstructed=combine(current["local"],current["remote"])[1])


class AnchorCapture(Capture):
    checks=("native","query_reconstructed","tile_reconstructed")

    def supports(self,scores,scores_at,q,k,scale):
        g=self.geom
        tile_starts=g.rows//256*256
        tile_scores=scores_at(tile_starts)
        causal=torch.arange(k.shape[-2],device=k.device)[None]<=tile_starts[:,None]
        tile_scores.masked_fill_(~causal,-torch.inf)
        return {"query":g.top(scores.softmax(-1)),"tile":g.top(tile_scores.softmax(-1))}

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        output=fused(module,q,k,v,mask,scaling,**kwargs)
        depth,layer=divmod(self.calls,24)
        self.calls+=1
        if module.layer_idx!=layer or self.pending is not None:
            raise ValueError("wrong layer or missing residual check")
        g=self.geom
        def scores_at(rows):
            return ((q[:,:,rows]@k.transpose(-1,-2))*scaling)[0].float()
        scores=scores_at(g.rows)
        scores.masked_fill_(~(g.local|g.far),-torch.inf)
        values=v[0].float()
        if depth==0:
            self.previous[layer]={}
            for arm,indices in self.supports(scores,scores_at,q,k,scaling).items():
                selected=g.mask(indices)
                self.previous[layer][arm]=(indices,statistics(scores,values,g.local,g.far,selected))
            pending={}
        else:
            pending=dict(native=output[0][0,g.rows].transpose(0,1).float())
            for arm,(indices,old) in self.previous[layer].items():
                current=statistics(scores,values,g.local,g.far,g.mask(indices))
                if float((current["full"][0]-scores.logsumexp(-1)).abs().max())>1e-4:
                    raise ValueError("unvisited partition lost mass")
                pending.update({arm+"_"+key:x for key,x in estimates(old,current).items()})
        self.pending=(depth,layer,pending)
        return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args(),AnchorCapture,first_limit=50)
