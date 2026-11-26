"""Intervene on a retrieved source at one decision while preserving earlier question states."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from cache_layout import PaddedFull
from core_depth_report import read
from layer_history import REV
from ouro_decode import decode
from ouro_frontier import load_ouro
from paired_retrieval import CAPACITY, PREFIX
from prompt_kv import last_prompt
from real_row_refresh import native_build
from recurrent_prefill import SharedPromptReader
from swapped_quotes import materials


POLICIES = ("wide","full_last","source","foil","remove","late")


def rerank(ranked, pins, remove, total):
    duplicate = (ranked[:, :, None] == pins).any(-1)
    order = torch.arange(ranked.shape[1], device=ranked.device)
    order = (order+duplicate.long()*ranked.shape[1]).argsort(-1)
    qty = total if remove else total-len(pins)
    kept = ranked.gather(1, order[:, :qty])
    return kept if remove else torch.cat((kept, pins.expand(len(ranked), -1)), 1)


def address_check():
    gen = torch.Generator().manual_seed(88001)
    for count in (12, 32):
        ranking = torch.stack([torch.randperm(96, generator=gen) for _ in range(7)])
        for start in (0, 15, 58):
            pins = torch.arange(start, start+4)
            for remove in (True, False):
                base = ranking[:, :count+4 if remove else count]
                result = rerank(base, pins, remove, count)
                for row, got in zip(base.tolist(),result.tolist(),strict=True):
                    outside = [x for x in row if x not in pins.tolist()]
                    expected = outside[:count] if remove else outside[:count-4]+pins.tolist()
                    if got!=expected or len(set(got))!=count:
                        raise ValueError("incorrect equal-width substitution")


class SourceReader(SharedPromptReader):
    def __init__(self, bank, model, device):
        super().__init__(bank,model,device)
        self.policy = None
        self.hit = {}

    def configure(self, policy=None, target=None, alternative=None):
        self.policy = policy
        self.width = 516 if policy=="remove" else 512
        self.late = {}
        self.hit = {}
        if policy is not None:
            self.target = target//8
            start = (alternative if policy=="foil" else target)//8-2
            self.pins = torch.arange(start,start+4,device=self.positions.device)

    def word_ids(self, blocks):
        if self.policy is None:
            return super().word_ids(blocks)
        if self.policy=="wide":
            self.hit[self.layer] = (blocks==self.target).any(-1)
            return super().word_ids(blocks)
        chosen = rerank(blocks,self.pins,self.policy=="remove",512)
        changed = super().word_ids(chosen)
        if self.policy=="late":
            self.late[self.layer] = torch.cat((self.near.expand(len(blocks),-1),changed),1)
            return super().word_ids(blocks)
        return changed

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        depth,self.layer = divmod(self.count,24)
        if self.policy=="late" and depth==2:
            self.selected[self.layer]=self.late[self.layer]
        return super().__call__(module,q,k,v,mask,scaling,**kwargs)


def locate(context, qs):
    cpu = context.tolist()
    found = {}
    for q in qs:
        needle = q["quote_ids"]
        ends = [j+len(needle) for j,x in enumerate(cpu) if x==needle[0] and cpu[j:j+len(needle)]==needle]
        if ends != [q["position"]]:
            raise ValueError("query must identify a unique position without using its answer")
        found[q["id"]]=ends[0]
    return found


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    address_check()
    tok=AutoTokenizer.from_pretrained(args.ouro,local_files_only=True)
    spec,contexts,qs,instruction=materials(args,tok)
    found=[locate(c,qs) for c in contexts]
    if found[0]!=found[1] or json.loads(args.manifest.read_text())!=spec:
        raise ValueError("different material or quotation query")
    if args.check:
        print("CPU block counts and unique quote addresses verified",found[0])
        return
    ref=read(args.reference)
    if ref[0]["revision"]!=REV or ref[0]["variants"]!=spec["variants"] or not args.output:
        raise ValueError("different reference material or missing output")
    baseline={r["swap"]:r["responses"] for r in ref if r["kind"]=="answer" and r["arm"]=="native"}
    model,_,source=load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,torch=str(torch.__version__),device=torch.musa.get_device_name(),
             prefix=PREFIX,policies=POLICIES,**spec)
        for swap,context in enumerate(contexts):
            tick=perf_counter()
            ids=context.to(args.device)
            bank,_=native_build(model,source,ids,CAPACITY,"native")
            last_prompt(model,source,bank,ids)
            reader=SourceReader(bank,model,ids.device)
            dense=PaddedFull()
            def step(tokens,pos,which):
                with patch.object(source,"eager_attention_forward",which):
                    for j,token in enumerate(tokens,pos):
                        bank.pos=j
                        which.begin(j)
                        pred=decode(model,bank,torch.tensor([[token]],device=ids.device),torch.tensor([j],device=ids.device),4)
                        if which.count!=96:
                            raise ValueError("incomplete query or recurrence")
                return pred.float().log_softmax(-1).cpu()
            step(instruction,PREFIX,reader)
            for q in qs:
                reader.configure()
                step(q["quote_ids"][:-1],PREFIX+len(instruction),reader)
                final=PREFIX+len(instruction)+len(q["quote_ids"])-1
                foil=next(x for x in qs if x["pair"]==q["pair"] and x["member"]!=q["member"])
                gold,other=(q["foil"],q["gold"]) if swap else (q["gold"],q["foil"])
                records={}
                for policy in POLICIES:
                    if policy!="full_last":
                        reader.configure(policy,found[swap][q["id"]],found[swap][foil["id"]])
                    lp=step(q["quote_ids"][-1:],final,dense if policy=="full_last" else reader)
                    records[policy]=dict(gold=gold,foil=other,gold_logp=float(lp[gold]),foil_logp=float(lp[other]),
                                         margin=float(lp[gold]-lp[other]),top=int(lp.argmax()),rank=1+int((lp>lp[gold]).sum()))
                    if policy=="wide":
                        old=baseline[swap][q["id"]]
                        if int(lp.argmax())!=old["top"] or max(abs(records["wide"][k]-old[k])
                                for k in ("margin","gold_logp","foil_logp"))>.02:
                            raise ValueError("terminal intervention changed its baseline")
                        if len(reader.hit)!=24:
                            raise ValueError("missing support audit")
                        hits=torch.stack([reader.hit[l] for l in range(24)]).int().cpu().tolist()
                emit(kind="answer",swap=swap,query=q["id"],source=found[swap][q["id"]],alternative=found[swap][foil["id"]],
                     reference_hit_by_layer_head=hits,responses=records)
                print(swap,q["id"],[round(r["margin"],2) for r in records.values()],flush=True)
            del reader,bank
            torch.musa.empty_cache()
            elapsed=perf_counter()-tick
            emit(kind="variant_complete",swap=swap,seconds=elapsed)
            if swap==0 and elapsed>47:
                break
        emit(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("ouro","texts","panel","original","reference","manifest"):
        p.add_argument(key,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
