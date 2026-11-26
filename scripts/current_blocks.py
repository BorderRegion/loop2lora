"""Separate current routing error from the contribution of all values outside a sparse working set."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from cache_layout import PaddedFull
from huginn_runtime import sync
from layer_history import REV, digest
from natural_decode import prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from real_read_sites import ScheduledReader, save_quality


ARMS = ("full4","wide4096","first_full_exact512","all_exact512","all_mean512",
        "all_mean4096","all_exact512_tail","all_mean512_tail")


class BlockMeans:
    def __init__(self,bank,keys_only=False):
        self.prefix = bank.prefix
        self.buffers = []
        for pair in bank.buffers:
            blocks = []
            for value in (pair[:1] if keys_only else pair):
                dest = value.new_zeros(1,value.shape[1],value.shape[2]//8,value.shape[-1])
                self.fill(dest,value,0,bank.prefix)
                blocks.append(dest)
            self.buffers.append((blocks[0],None if keys_only else blocks[1]))

    @staticmethod
    def fill(dest,value,start,end):
        original = value[:,:,start:end]
        reduced = original.unflatten(2,(-1,8)).mean(3,dtype=torch.float32)
        dest[:,:,start//8:end//8].copy_(reduced)

    def current(self,slot,k,v,position,local,need_keys,need_values):
        keys,values = self.buffers[slot]
        if position%16==0 and local>self.prefix:
            if need_keys:
                self.fill(keys,k,local-16,local)
            if need_values:
                self.fill(values,v,local-16,local)
        return keys,values

    def bytes(self):
        return sum(t.numel()*t.element_size() for pair in self.buffers for t in pair if t is not None)


class CurrentReader:
    def __init__(self,arm,bank,capacity,heads,device):
        self.first_full = arm=="first_full_exact512"
        self.use_means = arm.startswith("all_mean")
        self.use_tail = arm.endswith("_tail")
        self.width = 4096 if arm=="all_mean4096" else 512
        self.bank = bank
        self.positions = torch.arange(capacity,device=device)
        self.heads = torch.arange(heads,device=device)[:,None]

    def begin(self,pos):
        self.count = 0
        self.pos = pos
        self.end = pos+1
        self.local = (pos//16-1)*16
        self.near = torch.cat((self.positions[:16],self.positions[self.local:self.end]))

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        slot = self.count
        self.count += 1
        if mask is not None or dropout or module.layer_idx!=slot%24:
            raise ValueError("unexpected recurrent attention call")
        if self.use_means or self.use_tail:
            ck,cv = self.bank.current(slot,k,v,self.pos,self.local,self.use_means,self.use_tail)
        if self.use_means:
            coarse = (q @ ck.transpose(-1,-2))*scaling
            ranking = coarse[0,:,0,2:self.local//8]
        else:
            scores = (q @ k.transpose(-1,-2))*scaling
            scores[...,self.end:].fill_(-torch.inf)
            prob = scores.float().softmax(-1)
            if self.first_full and slot<24:
                return (prob.to(v.dtype) @ v).transpose(1,2).contiguous(),None
            ranking = prob[0,:,0,16:self.local].unflatten(-1,(-1,8)).sum(-1)
        blocks = ranking.topk(min(self.width//8,ranking.shape[1]),dim=-1).indices.sort(-1).values+2
        far = (blocks[:,:,None]*8+self.positions[:8]).flatten(1)
        ids = torch.cat((self.near.expand(q.shape[1],-1),far),dim=-1)
        vv = v[0,self.heads,ids][None]
        gather = ids[None,:,None]
        if self.use_means:
            kk = k[0,self.heads,ids][None]
            exact = (q @ kk.transpose(-1,-2))*scaling
        else:
            exact = scores.gather(-1,gather)
        if not self.use_tail:
            chosen = exact.float().softmax(-1)
            return (chosen.to(v.dtype) @ vv).transpose(1,2).contiguous(),None
        if self.use_means:
            coarse = coarse.float()+math.log(8)
            coarse[...,:2].fill_(-torch.inf)
            coarse[...,self.local//8:].fill_(-torch.inf)
            coarse.scatter_(-1,blocks[None,:,None],-torch.inf)
            joint = torch.cat((exact.float(),coarse),dim=-1).softmax(-1)
            chosen,cold = joint.split((ids.shape[-1],coarse.shape[-1]),dim=-1)
        else:
            chosen = prob.gather(-1,gather)
            cold = prob.new_zeros(1,q.shape[1],1,k.shape[2]//8)
            cold[0,:,0,2:self.local//8] = ranking
            cold.scatter_(-1,blocks[None,:,None],0.)
        result = (chosen.to(v.dtype)@vv).float()+(cold.to(v.dtype)@cv).float()
        return result.to(v.dtype).transpose(1,2).contiguous(),None


def check_identities(device):
    g = torch.Generator().manual_seed(6042)
    q = torch.randn(1,2,1,8,generator=g).to(device)
    k = torch.randn(1,2,1024,8,generator=g).to(device)
    v = torch.randn(1,2,128,8,generator=g).repeat_interleave(8,dim=2).to(device)
    module = SimpleNamespace(layer_idx=0)
    errors = {}
    for arm in ("all_exact512_tail","all_mean512_tail"):
        if arm=="all_mean512_tail":
            k = k[:,:,::8].repeat_interleave(8,dim=2)
        bank = BlockMeans(SimpleNamespace(prefix=1024,buffers=[(k,v)]))
        reader = CurrentReader(arm,bank,1024,2,device)
        full = PaddedFull()
        full.begin(956)
        reader.begin(956)
        reference,_ = full(module,q,k,v,None,8**-.5)
        actual,_ = reader(module,q,k,v,None,8**-.5)
        err = (reference-actual).abs().max().item()
        if not err<.002:
            raise ValueError(f"block replacement identity failed: {arm} {err}")
        errors[arm] = err
    return errors


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    raw = [json.loads(s) for s in args.reference.read_text().splitlines()]
    prior = [json.loads(s) for s in args.sites.read_text().splitlines()]
    for source_rows in (raw,prior):
        if source_rows[-1]["kind"]!="complete" or source_rows[0]["revision"]!=REV:
            raise ValueError("incomplete prior data")
    ref = {(r["i"],r["j"],r["arm"]):r for r in raw if r["kind"]=="token"}
    wide_ref = {(r["i"],r["j"]):r for r in prior if r["kind"]=="token" and r["arm"]=="wide4096"}
    docs = {r["name"]:r for r in raw if r["kind"]=="document"}
    prefix = raw[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,warmup=7,
              arms=ARMS,observations=63,block_size=8)
        write(kind="checks",**check_identities(args.device))
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("changed natural prefix")
            ids = cpu.to(args.device)
            bank = prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width = True
            sync(args.device)
            index_tick = perf_counter()
            means = BlockMeans(bank)
            sync(args.device)
            arms = [ARMS[0],*(ARMS[:0:-1] if i else ARMS[1:])]
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,
                  prefill_seconds=index_tick-tick,index_seconds=perf_counter()-index_tick,
                  index_bytes=means.bytes(),arms=arms)
            for arm in arms:
                if arm=="full4":
                    reader = PaddedFull()
                elif arm=="wide4096":
                    reader = ScheduledReader(source.eager_attention_forward,arm,len(ids),model.config.num_attention_heads,args.device)
                else:
                    reader = CurrentReader(arm,means,len(ids),model.config.num_attention_heads,args.device)
                lp,times = run_arm(model,source,bank,ids,prefix,arm,args.device,reader)
                if arm=="full4":
                    teacher = lp
                def record(**row):
                    key = (i,row["j"])
                    if arm=="wide4096" and key in wide_ref:
                        old = wide_ref[key]
                        if old["top"]!=row["top"] or max(abs(old[s]-row[s]) for s in ("kl","nll"))>.0001:
                            raise ValueError("wide control differs from E041")
                    write(**row)
                save_quality(record,arm,i,lp,times,teacher,cpu[prefix+1:],ref)
                print("measured",i,arm,round(perf_counter()-tick,1),flush=True)
            del reader,means,bank
            if args.device=="musa":
                torch.musa.empty_cache()
            seconds = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=seconds)
            if i==0 and seconds>125:
                write(kind="resource_gate",second_document=False)
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","sites","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
