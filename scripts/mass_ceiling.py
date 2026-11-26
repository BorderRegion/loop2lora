"""Test exact mass-maximizing block and token supports at the same fixed sparse budget."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import match, score
from history_source import run_positions
from layer_history import REV, digest
from natural_decode import prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


ARMS = ("early_exact","middle_only","final_only","each_block","each_token")


class MassReader(SharedReader):
    def __init__(self, mode, means, capacity, heads, device):
        super().__init__("shared4096",means,None,capacity,heads,device)
        self.selection_mode = mode
        self.quality = {}

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        slot = self.count
        visit,layer = divmod(slot,24)
        mode = self.selection_mode
        exact = mode.startswith("each_") or visit == {"early_exact":0,"middle_only":1,"final_only":2}.get(mode)
        if not exact:
            return super().__call__(module,q,k,v,mask,scaling,dropout,**kwargs)
        if module.layer_idx!=layer or mask is not None or dropout:
            raise ValueError("unexpected visit")
        self.count += 1
        raw = ((q @ k.transpose(-1,-2))*scaling)[0,:,0,:self.pos+1].float()
        probs = raw.softmax(-1)
        remote = probs[:,16:self.local]
        marginal = remote.reshape(remote.shape[0],-1,8).sum(-1)
        # Log-sum-exp breaks underflow ties for blocks with very small probability.
        block_log_mass = raw[:,16:self.local].reshape(raw.shape[0],-1,8).logsumexp(-1)
        best_blocks = block_log_mass.topk(512,dim=-1,sorted=False).indices
        block_ids = self.word_ids(best_blocks+2)
        near_mass = probs.index_select(1,self.near).sum(-1)
        block_mass = near_mass+marginal.gather(1,best_blocks).sum(-1)
        keep = block_ids
        if mode.startswith("each_"):
            chosen = raw[:,16:self.local].topk(4096,dim=-1,sorted=False).indices
            word_mass = near_mass+remote.gather(1,chosen).sum(-1)
            if mode=="each_token":
                keep = chosen.sort(-1).values+16
            mass = torch.stack((block_mass,word_mass),dim=-1)
        else:
            mass = block_mass[:,None]
        self.quality[self.pos,slot] = mass.detach()
        indices = torch.cat((self.near.expand(q.shape[1],-1),keep),dim=-1)
        if visit==0:
            self.selected[layer] = indices
        kk = k[0,self.heads,indices][None]
        vv = v[0,self.heads,indices][None]
        scores = ((q @ kk.transpose(-1,-2))*scaling).float()
        return (scores.softmax(-1).to(v.dtype) @ vv).transpose(1,2).contiguous(),None


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    prior,core=read(args.reference),read(args.core)
    if prior[0]["revision"]!=REV or core[0]["revision"]!=REV:
        raise ValueError("changed model")
    refs={(r["i"],r["j"],r["arm"]):r for r in prior if r["kind"]=="token"}
    truth={(r["i"],r["j"]):r for r in core if r["kind"]=="token" and r["arm"]=="full4"}
    docs={r["name"]:r for r in prior if r["kind"]=="document"}
    prefix=prior[0]["prefix"]
    model,tok,source=load_ouro(args.ouro,args.device)
    arms=ARMS
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,
              remote_tokens=4096,block=8,first_arms=list(ARMS))
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("different book")
            if not (args.snapshots/f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
                raise FileNotFoundError("missing original prefix")
            ids=cpu.to(args.device)
            order=list(range(prefix,len(ids)-1))
            bank=prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width=True
            teacher,_=run_arm(model,source,bank,ids,prefix,"full4",args.device,PaddedFull())
            for j,t in enumerate(teacher):
                match(score(t,t,int(cpu[prefix+j+1])),truth[i,j])
            saved=[[t[:,:,prefix:].clone() for t in pair] for pair in bank.buffers]
            means=BlockMeans(bank,keys_only=True)
            def reset():
                for pair,suffix in zip(bank.buffers,saved,strict=True):
                    for t,source_tensor in zip(pair,suffix,strict=True):
                        t[:,:,prefix:].copy_(source_tensor)
                for l in range(24):
                    means.fill(means.buffers[l][0],bank.buffers[l][0],prefix,order[-1]//8*8)
            reset()
            common=SharedReader("shared4096",means,None,len(ids),model.config.num_attention_heads,args.device)
            check=run_positions(model,source,bank,common,ids,[order[-1],order[31],order[0]],(0,2,3),args.device)
            for pos,(lp,_) in check.items():
                match(score(lp,teacher[pos-prefix],int(cpu[pos+1])),refs[i,pos-prefix,"wide_teacher"])
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,arms=arms)
            outcomes={}
            for arm in arms:
                reset()
                reader=MassReader(arm,means,len(ids),model.config.num_attention_heads,args.device)
                lp=run_positions(model,source,bank,reader,ids,reversed(order),(0,2,3),args.device)
                slots=sorted(s for pos,s in reader.quality if pos==prefix)
                accum=torch.stack([torch.stack([reader.quality[pos,s] for s in slots]) for pos in order]).cpu()
                if accum.shape[-1]==2 and (accum[...,1]-accum[...,0]).min().item() < -1e-5:
                    raise ValueError("block cover exceeds optimal token mass")
                if not ((accum>=-1e-6)&(accum<=1.00001)).all():
                    raise ValueError("invalid covered probability")
                scores=[]
                for j,pos in enumerate(order):
                    label=int(cpu[pos+1])
                    rec=score(lp[pos][0],teacher[j],label)
                    steps=accum[j].reshape(-1,24,accum.shape[-2],accum.shape[-1]).mean((1,2))
                    write(kind="token",i=i,j=j,arm=arm,label=label,mean_retained_by_visit=steps.tolist(),**rec)
                    scores.append(rec)
                outcomes[arm]=mean(r["kl"] for r in scores)
                write(kind="arm_complete",i=i,arm=arm,kl=outcomes[arm],slots=slots,
                      head_retained=accum.mean(0).tolist())
                print(i,arm,round(outcomes[arm],5),round(perf_counter()-tick,1),flush=True)
            if i==0:
                ref={a:mean(refs[i,j,a]["kl"] for j in range(len(order))) for a in ("wide_teacher","full_teacher")}
                continue_panel=min(outcomes.values())<=max(.02,ref["wide_teacher"]-.4*(ref["wide_teacher"]-ref["full_teacher"]))
                better=min(("middle_only","final_only"),key=outcomes.get)
                arms=("early_exact",better,"each_block","each_token") if continue_panel else ("each_block","each_token")
                write(kind="decision",second_arms=list(arms),first_qualified=continue_panel)
            elapsed=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            del saved,means,bank,reader,common,reset
            if args.device=="musa":
                torch.musa.empty_cache()
            if i==0 and elapsed>95:
                write(kind="gate",reason="first book exceeded 95 seconds")
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","core","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
