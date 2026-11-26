"""Use paired late and early samples to estimate omitted attention mass and values."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from evaluate import metrics
from layer_history import Layout,REV,digest,documents
from ouro_frontier import load_ouro


ARMS = ("top_two","importance","paired_unit","paired_fit","uniform_fit")
SAMPLES = 8


def sampled_values(values,indices):
    head = torch.arange(values.shape[1],device=values.device)[:,None,None]
    return values[0][head,indices[0]].unsqueeze(0)


def estimates(logits,values,anchor,mode):
    lw = logits-anchor["log_g"]
    w = lw.softmax(-1)
    mean = (w.unsqueeze(-1)*values).sum(-2)
    coefficient = torch.zeros_like(mean[...,:1])
    if mode=="paired_unit":
        coefficient = torch.ones_like(coefficient)
    elif mode in ("paired_fit","uniform_fit"):
        influence = w.unsqueeze(-1)*(values-mean.unsqueeze(-2))
        old = anchor["influence"].float()
        cov = (influence*old).sum((-2,-1))
        coefficient = (cov/anchor["variance"].clamp_min(1e-15)).clamp(0,1).unsqueeze(-1)
    mean = mean+coefficient*anchor["difference"]
    log_mass = lw.logsumexp(-1,keepdim=True)-anchor["old_ratio"]
    return log_mass,mean,coefficient,1/w.square().sum(-1)


def algebra_check():
    # Constant score shift and value translation are exact for any particular sample.
    s = torch.tensor([[.4,-1.,1.2,.1]],dtype=torch.float64)
    v = torch.tensor([[[1.,2.],[-.5,1.],[3.,-2.],[1.5,.4]]],dtype=s.dtype)
    p = s.softmax(-1)
    idx = torch.tensor([0,2,2,3])
    log_g = (p*.5+.5/4).log()[:,idx]
    old_lw = p.log()[:,idx]-log_g
    sample_v = v[:,idx]
    old_mean = (p.unsqueeze(-1)*v).sum(-2)
    old_sample = (old_lw.softmax(-1).unsqueeze(-1)*sample_v).sum(-2)
    pack = dict(log_g=log_g,old_ratio=old_lw.logsumexp(-1,keepdim=True),difference=old_mean-old_sample)
    log_z,mu,_,_ = estimates(s[:,idx]+2.3,sample_v+.7,pack,"paired_unit")
    error = max((log_z-s.logsumexp(-1,keepdim=True)-2.3).abs().max().item(),
                (mu-old_mean-.7).abs().max().item())
    if error>1e-12:
        raise ValueError("constant tilt and translation identity failed")
    return error


class Reader:
    def __init__(self,layout,mode,seed,check,hot_blocks=None,full_depths=(1,3)):
        self.layout,self.mode,self.seed,self.check = layout,mode,seed,check
        self.visits = [0]*24
        self.hot_blocks = (2 if mode=="top_two" else 1) if hot_blocks is None else hot_blocks
        self.full_depths = full_depths
        self.memory = {}
        self.errors,self.diagnostics = [],[]
        blocks = torch.arange(layout.length//8,device=layout.block.device)//2
        self.far_blocks = (blocks[None,:]>0)&(blocks[None,:]<layout.block[:,None]-1)
        self.far = layout.causal & ~layout.near

    def keep(self,prob,count):
        n = self.layout.length
        mass = prob.reshape(1,prob.shape[1],n,n//8,8).sum(-1)
        peaks = mass.masked_fill(~self.far_blocks,-1).topk(min(count,n//8),dim=-1).indices
        selected = torch.zeros_like(mass,dtype=torch.bool).scatter_(-1,peaks,True)
        remote = selected.repeat_interleave(8,dim=-1)
        return self.layout.near | (self.far & remote)

    def anchor(self,layer,depth,scores,v,prob):
        keep = self.keep(prob,self.hot_blocks)
        if self.mode=="top_two":
            self.memory[layer] = dict(keep=keep)
            return
        rest = self.layout.causal & ~keep
        active = rest.any(-1,keepdim=True)
        allowed = rest | (~active & (self.layout.key==0))
        masked = scores.float().masked_fill(~allowed,-torch.inf)
        log_z = masked.logsumexp(-1,keepdim=True)
        log_p = masked-log_z
        pa = log_p.exp()
        uniform = allowed.float()/allowed.sum(-1,keepdim=True)
        g = uniform if self.mode=="uniform_fit" else .5*(pa+uniform)
        # Exact integer prefix sums keep zero-probability runs perfectly flat.
        tickets = (g*(1<<30)).round().long()
        cdf = tickets.cumsum(-1)
        total = cdf[...,-1:]
        gen = torch.Generator().manual_seed(self.seed+layer+24*depth)
        noise = torch.rand((*scores.shape[:-1],SAMPLES),generator=gen).to(scores.device)
        draws = ((torch.arange(SAMPLES,device=scores.device)+noise)/SAMPLES).clamp_max(1.-2**-24)
        target = (draws.double()*total.double()).long().minimum(total-1)
        indices = torch.searchsorted(cdf.contiguous(),target.contiguous(),right=True)
        chosen_tickets = tickets.gather(-1,indices)
        if not chosen_tickets.gt(0).all() or (self.check and not allowed.gather(-1,indices).all()):
            raise ValueError("sample outside known causal far set")
        log_g = (chosen_tickets.float()/total.float()).log()
        old_lw = log_p.gather(-1,indices)-log_g
        # The full conditional mean is shared by the sparse visits following this anchor.
        old_mean = (pa.to(v.dtype)@v).float()
        pack = dict(keep=keep,active=active,indices=indices,log_g=log_g,
                    old_ratio=old_lw.logsumexp(-1,keepdim=True))
        if self.mode=="mass_only":
            pack["old_mean"] = old_mean
            self.memory[layer] = pack
            return
        old_w = old_lw.softmax(-1)
        old_values = sampled_values(v,indices).float()
        old_sample = (old_w.unsqueeze(-1)*old_values).sum(-2)
        pack["difference"] = old_mean-old_sample
        if self.mode in ("paired_fit","uniform_fit"):
            influence = (old_w.unsqueeze(-1)*(old_values-old_sample.unsqueeze(-2))).to(v.dtype)
            pack.update(influence=influence,variance=influence.float().square().sum((-2,-1)))
        self.memory[layer] = pack
        if self.check:
            est,mu,_,_ = estimates(scores.float().gather(-1,indices),old_values,pack,"paired_unit")
            self.errors.append(torch.stack(((est-log_z).abs().max(),(mu-old_mean).abs().max())))

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        layer = module.layer_idx
        self.visits[layer] += 1
        depth = self.visits[layer]
        scores = (q@k.transpose(-1,-2))*scaling+mask[:,:,:,:k.shape[2]]
        if depth in self.full_depths:
            prob = scores.float().softmax(-1)
            out = prob.to(v.dtype)@v
            self.anchor(layer,depth,scores,v,prob)
        else:
            pack = self.memory[layer]
            if depth==4 or depth+1 in self.full_depths:
                del self.memory[layer]
            kept = scores.float().masked_fill(~pack["keep"],-torch.inf)
            out = kept.softmax(-1).to(v.dtype)@v
            if self.mode!="top_two":
                ix = pack["indices"]
                selected_scores = scores.float().gather(-1,ix)
                if self.mode=="mass_only":
                    lw = selected_scores-pack["log_g"]
                    log_z = lw.logsumexp(-1,keepdim=True)-pack["old_ratio"]
                    far = pack["old_mean"]
                    coef = torch.zeros_like(log_z)
                    ess = 1/lw.softmax(-1).square().sum(-1)
                else:
                    val = sampled_values(v,ix).float()
                    log_z,far,coef,ess = estimates(selected_scores,val,pack,self.mode)
                mix = (log_z-kept.logsumexp(-1,keepdim=True)).sigmoid()*pack["active"]
                out = ((1-mix)*out.float()+mix*far).to(v.dtype)
                self.diagnostics.append(torch.stack((ess[:,:,-128:].mean(),coef[:,:,-128:].mean(),
                                                     mix[:,:,-128:].mean())))
        return out.transpose(1,2).contiguous(),None


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    err = algebra_check()
    prev = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if prev[-1]["kind"]!="complete" or prev[0]["revision"]!=REV:
        raise ValueError("unverified E032 reference")
    pinned = {(r["corpus"],r["i"]):r for r in prev if r["kind"]=="document"}
    gold = {(r["corpus"],r["i"],r["arm"]):r for r in prev if r["kind"]=="article"}
    model,tok,source = load_ouro(args.ouro,args.device)
    docs = documents(args,tok)
    layout = Layout(512,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",reference=prev[0],arms=ARMS,samples=SAMPLES,old_mixture=.5,
              identity_error=err,torch=str(torch.__version__))
        for dn,(corpus,i,ids,meta) in enumerate(docs):
            ref = pinned[corpus,i]
            if (ref["token_sha256"],ref["metadata"])!=(digest(ids),meta):
                raise ValueError("changed natural input")
            write(**ref)
            x = ids[:-1].to(args.device)[None]
            labels = ids[-128:].to(args.device)
            _,native,_ = model.model(input_ids=x,use_cache=False)
            teacher = model.lm_head(native[-1][:,-128:]).float().log_softmax(-1)
            for d in (3,4):
                lp = model.lm_head(native[d-1][:,-128:]).float().log_softmax(-1)
                m = metrics(lp,teacher,labels)
                previous = gold[corpus,i,f"native{d}"]
                if max(abs(previous[k]-v) for k,v in m.items())>1e-5:
                    raise ValueError("changed native readout")
                write(**previous)
            for mode in ARMS:
                reader = Reader(layout,mode,633000+dn*1000,dn==0 and mode=="paired_fit")
                with patch.object(source,"eager_attention_forward",reader):
                    _,states,_ = model.model(input_ids=x,use_cache=False)
                if reader.visits!=[4]*24 or reader.memory:
                    raise ValueError("incomplete visits or anchors")
                lp = model.lm_head(states[-1][:,-128:]).float().log_softmax(-1)
                write(kind="article",corpus=corpus,i=i,arm=mode,**metrics(lp,teacher,labels))
                if reader.diagnostics:
                    diag = torch.stack(reader.diagnostics).mean(0).tolist()
                    write(kind="diagnostics",corpus=corpus,i=i,arm=mode,ess=diag[0],beta=diag[1],far_mass=diag[2])
                if reader.errors:
                    mass,val = torch.stack(reader.errors).amax(0).tolist()
                    write(kind="check",log_mass_error=mass,anchor_value_error=val)
                    if max(mass,val)>.0001:
                        raise ValueError("real anchor change-of-measure identity failed")
            print("scored",corpus,i,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","assets","books","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
