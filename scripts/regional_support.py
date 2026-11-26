"""Select one eight-token block per causal region, without ranking the entire history."""

import argparse
from pathlib import Path

import torch

from anchor_partitions import AnchorCapture
from attention_partitions import main


class RegionalCapture(AnchorCapture):
    checks=("native","region_reconstructed","centroid_reconstructed")

    def supports(self,scores,scores_at,q,k,scale):
        g=self.geom
        masses=scores.unflatten(-1,(-1,8)).logsumexp(-1)
        centroids=k.unflatten(-2,(-1,8)).mean(-2)
        estimate=((q[:,:,g.rows]@centroids.transpose(-1,-2))*scale)[0].float()
        result={}
        first_block=16*torch.arange(g.largest,device=q.device)
        for name,weights in (("region",masses),("centroid",estimate)):
            weights=weights[...,:16*g.largest].masked_fill(~g.far[:,::8][:,:16*g.largest],-torch.inf)
            choices=weights.unflatten(-1,(-1,16)).argmax(-1)
            result[name]=first_block+choices
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args(),RegionalCapture,first_limit=50)
