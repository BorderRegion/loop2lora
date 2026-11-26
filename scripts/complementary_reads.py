"""Measure the effect of coupling equal-marginal block samples across recurrent visits."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from cache_layout import PaddedFull
from current_blocks import BlockMeans,CurrentReader
from huginn_runtime import sync
from layer_history import REV,digest
from natural_decode import prefill,run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from real_read_sites import save_quality


ARMS = ("full4","shared1024","repeat","per_loop1024","independent","shared2560",
        "cycle","per_loop4096","cycle_plain","shared4096")


class Offsets:
    def __init__(self,heads,device):
        generator = torch.Generator().manual_seed(6043)
        random = torch.randint(4,(4,24,heads,64),generator=generator)
        base = 4*torch.arange(64)
        self.tables = {}
        for name in ("repeat","independent","cycle"):
            visits = []
            for depth in range(4):
                offset = random[depth] if name=="independent" else random[0]
                if name=="cycle":
                    offset = offset+depth
                visits.append(torch.stack([base+(offset+phase)%4 for phase in range(4)]))
            self.tables[name] = torch.stack(visits).to(device)

    def check(self):
        tables = {name:t.cpu() for name,t in self.tables.items()}
        if not all(torch.equal(tables["cycle"][0],v[0]) for v in tables.values()):
            raise ValueError("first draw differs between couplings")
        within = tables["cycle"]%4
        expected = torch.arange(4)[:,None,None,None,None].expand_as(within)
        if not torch.equal(within.sort(0).values,expected):
            raise ValueError("cyclic samples do not exactly partition the candidate set")
        g = torch.Generator().manual_seed(431)
        logits = torch.randn(320,dtype=torch.float64,generator=g)
        value = torch.randn(320,5,dtype=torch.float64,generator=g)
        den,num = logits.exp(),logits.exp()[:,None]*value
        choices = tables["cycle"][:,1,7,0]+64
        errs = []
        for terms in (den,num):
            across = terms[:64].sum(0)+4*terms[choices].sum(1).mean(0)
            errs.append((across-terms.sum(0)).abs().max().item())
        if max(errs)>1e-9:
            raise ValueError("unnormalized constant-field identity failed")
        return max(errs)


class SharedReader:
    def __init__(self,arm,means,offsets,capacity,heads,device):
        self.means = means
        self.offsets = offsets
        self.positions = torch.arange(capacity,device=device)
        self.heads = torch.arange(heads,device=device)[:,None]
        self.mode = "cycle" if arm=="cycle_plain" else arm
        self.sampled = self.mode in ("cycle","independent","repeat")
        self.weighted = self.sampled and arm!="cycle_plain"
        self.width = 320 if self.sampled else {"shared1024":128,"shared2560":320,"shared4096":512}[arm]

    def begin(self,pos):
        self.pos,self.count = pos,0
        self.local = (pos//16-1)*16
        self.near = torch.cat((self.positions[:16],self.positions[self.local:pos+1]))
        self.selected = {}
        self.proposals = {}

    def word_ids(self,blocks):
        ordered = blocks.sort(-1).values
        return (ordered[:,:,None]*8+self.positions[:8]).flatten(1)

    def select_first(self,slot,q,k,v,scaling):
        ck,_ = self.means.current(slot,k,v,self.pos,self.local,True,False)
        rank = ((q @ ck.transpose(-1,-2))*scaling)[0,:,0,2:self.local//8]
        blocks = rank.topk(self.width,dim=-1,sorted=True).indices+2
        keep = self.word_ids(blocks[:,:64] if self.sampled else blocks)
        self.selected[slot] = torch.cat((self.near.expand(q.shape[1],-1),keep),dim=-1)
        if self.sampled:
            self.proposals[slot] = blocks[:,64:]

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        slot = self.count
        self.count += 1
        depth,layer = divmod(slot,24)
        if mask is not None or dropout or module.layer_idx!=layer:
            raise ValueError("invalid recurrent visit")
        if depth==0:
            self.select_first(slot,q,k,v,scaling)
        ids = self.selected[layer]
        if self.sampled:
            choices = self.offsets.tables[self.mode][depth,self.pos%4,layer]
            middle = self.word_ids(self.proposals[layer].gather(-1,choices))
            ids = torch.cat((ids,middle),dim=-1)
        kk,vv = k[0,self.heads,ids][None],v[0,self.heads,ids][None]
        scores = ((q @ kk.transpose(-1,-2))*scaling).float()
        if self.weighted:
            scores[...,-512:].add_(math.log(4))
        output = scores.softmax(-1).to(v.dtype) @ vv
        return output.transpose(1,2).contiguous(),None


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    raw = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if raw[-1]["kind"]!="complete" or raw[0]["revision"]!=REV:
        raise ValueError("incomplete E042 reference")
    ref = {(r["i"],r["j"],r["arm"]):r for r in raw if r["kind"]=="token"}
    docs = {r["name"]:r for r in raw if r["kind"]=="document"}
    prefix = raw[0]["prefix"]
    model,tok,source = load_ouro(args.ouro,args.device)
    offsets = Offsets(model.config.num_attention_heads,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,warmup=7,arms=ARMS,
              observations=63,seed=6043,constant_field_error=offsets.check())
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("natural text changed")
            ids = cpu.to(args.device)
            bank = prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width = True
            means = BlockMeans(bank,keys_only=True)
            sync(args.device)
            arms = [ARMS[0],*(ARMS[:0:-1] if i else ARMS[1:])]
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,arms=arms,
                  setup_seconds=perf_counter()-tick,all_depth_key_mean_bytes=means.bytes(),
                  first_depth_key_mean_bytes=means.bytes()//4)
            for arm in arms:
                if arm=="full4":
                    reader = PaddedFull()
                elif arm.startswith("per_loop"):
                    reader = CurrentReader("all_mean512",means,len(ids),model.config.num_attention_heads,args.device)
                    reader.width = int(arm[8:])
                else:
                    reader = SharedReader(arm,means,offsets,len(ids),model.config.num_attention_heads,args.device)
                lp,times = run_arm(model,source,bank,ids,prefix,arm,args.device,reader)
                if arm=="full4":
                    teacher = lp
                def record(**row):
                    if arm=="per_loop4096":
                        e = ref[i,row["j"],"all_mean4096"]
                        if e["top"]!=row["top"] or max(abs(e[k]-row[k]) for k in ("kl","nll"))>.0001:
                            raise ValueError("per-loop working set changed")
                    write(**row)
                save_quality(record,arm,i,lp,times,teacher,cpu[prefix+1:],ref)
                print("measured",i,arm,round(perf_counter()-tick,1),flush=True)
            del reader,means,bank
            if args.device=="musa":
                torch.musa.empty_cache()
            seconds = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=seconds)
            if i==0 and seconds>120:
                write(kind="resource_gate",second_document=False)
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
