"""Test blinded quotation retrieval under matching and swapped real 32K contexts."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from current_blocks import BlockMeans, CurrentReader
from huginn_runtime import sync
from layer_history import REV, digest
from lookup_report import summaries
from natural_decode import prefill
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids


class QueryBank:
    def __init__(self, bank, length):
        self.bank, self.end = bank, bank.prefix+length
        if self.end > bank.capacity:
            raise ValueError("query exceeds saved cache capacity")

    def update(self, key, value, layer_idx, cache_kwargs):
        k,v = self.bank.buffers[layer_idx]
        k[:,:,self.bank.prefix:self.end].copy_(key)
        v[:,:,self.bank.prefix:self.end].copy_(value)
        return k,v

    def get_seq_length(self, layer_idx=0):
        return self.bank.prefix


def reader(arm, means, bank, heads, device):
    if arm=="full4":
        return PaddedFull()
    if arm=="per_loop4096":
        return CurrentReader("all_mean4096",means,bank.capacity,heads,device)
    if arm=="shared4096":
        return SharedReader(arm,means,None,bank.capacity,heads,device)
    raise ValueError(arm)


def batch_forward(model, source, bank, means, arm, tokens, device, all_rows=False):
    x = torch.tensor(tokens,device=device)
    positions = torch.arange(bank.prefix,bank.prefix+len(tokens),device=device)
    heads = model.config.num_attention_heads
    if arm=="full4":
        future = torch.arange(bank.capacity,device=device)[None,:] > positions[:,None]

        def attention(module,q,k,v,mask,scaling,dropout=0.,**kwargs):
            if mask is not None or dropout:
                raise ValueError("unexpected native attention parameters")
            scores = ((q @ k.transpose(-1,-2))*scaling).masked_fill_(future,-torch.inf)
            output = scores.float().softmax(-1).to(v.dtype) @ v
            return output.transpose(1,2).contiguous(),None
    else:
        readers = [reader(arm,means,bank,heads,device) for _ in tokens]
        for j,r in enumerate(readers):
            r.begin(bank.prefix+j)

        def attention(module,q,k,v,mask,scaling,**kwargs):
            values = [r(module,q[:,:,j:j+1],k,v,mask,scaling,**kwargs)[0] for j,r in enumerate(readers)]
            return torch.cat(values,dim=1),None

    model.model.total_ut_steps = 4
    with patch.object(source,"eager_attention_forward",attention):
        _,states,_ = model.model(input_ids=x[None],past_key_values=QueryBank(bank,len(tokens)),
                                 position_ids=positions[None],cache_position=positions,
                                 attention_mask={"full_attention":None},use_cache=True)
    if arm!="full4" and any(r.count!=96 for r in readers):
        raise ValueError("incomplete sparse query")
    depths = ((3,"full4"),(2,"full3")) if arm=="full4" else ((3,arm),)
    return {name:model.lm_head(states[idx][0] if all_rows else states[idx][0,-1:]).float().log_softmax(-1).cpu()
            for idx,name in depths}


def checks(model, source, bank, means, arm, question, device):
    tokens = question["tail_ids"][:3]
    batch = batch_forward(model,source,bank,means,arm,tokens,device,True)[arm]
    changed = batch_forward(model,source,bank,means,arm,tokens[:2]+[question["gold"]],device,True)[arm]
    if tokens[-1]==question["gold"]:
        raise ValueError("causality check did not change an input")
    earlier = (changed[:2]-batch[:2]).abs().max().item()
    scores = []
    for j,x in enumerate(tokens):
        bank.pos = bank.prefix+j
        r = reader(arm,means,bank,model.config.num_attention_heads,device)
        r.begin(bank.pos)
        with patch.object(source,"eager_attention_forward",r):
            lp = decode(model,bank,torch.tensor([[x]],device=device),torch.tensor([bank.pos],device=device),4)
        scores.append(lp.float().log_softmax(-1).cpu())
    sequential = torch.stack(scores)
    kl = (sequential.exp()*(sequential-batch)).sum(-1).max().item()
    if earlier>1e-5 or not kl<.005:
        raise ValueError(f"causal or sequential mismatch on {arm}: {earlier}, {kl}")
    return dict(arm=arm,earlier_max_logp_change=earlier,batch_max_sequential_kl=kl)


def sequential_questions(model, source, bank, means, queries, device, write):
    arm = "per_loop4096"
    stem = queries[0]["tail_ids"][:-12]
    if not stem or any(q["tail_ids"][:-12]!=stem for q in queries):
        raise ValueError("instruction is not an identical token prefix")
    r = reader(arm,means,bank,model.config.num_attention_heads,device)
    positions = torch.arange(bank.capacity,device=device)

    def forward(tokens, start):
        ids = torch.tensor(tokens,device=device)
        for j in range(len(tokens)):
            bank.pos = start+j
            r.begin(bank.pos)
            logits = decode(model,bank,ids[j:j+1][None],positions[bank.pos:bank.pos+1],4)
            if r.count!=96:
                raise ValueError("incomplete sequential attention")
        return logits.float().log_softmax(-1).cpu()

    with patch.object(source,"eager_attention_forward",r):
        forward(stem,bank.prefix)
        for i,q in enumerate(queries):
            last = forward(q["tail_ids"][len(stem):],bank.prefix+len(stem))
            if i==0:
                first = last
            yield q,{arm:last[None]}
        replay = forward(queries[0]["tail_ids"][len(stem):],bank.prefix+len(stem))
        error = (first-replay).abs().max().item()
        if error>1e-5:
            raise ValueError(f"replayed prefix changed the final distribution by {error}")
        write(kind="check",arm=arm,common_prefix=len(stem),direct_vs_replayed_query_max_logp_change=error)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    manifest = json.loads(args.queries.read_text())
    if manifest["revision"]!=REV:
        raise ValueError("changed model revision")
    prefix, queries = manifest["prefix"], manifest["queries"]
    model,tok,source = load_ouro(args.ouro,args.device)
    docs = list(source_ids(args,tok))
    for (name,offset,cpu),saved in zip(docs,manifest["books"],strict=True):
        if ((name,offset,digest(cpu),digest(cpu[:prefix]),len(cpu)) !=
                (saved["name"],saved["char_offset"],saved["token_sha256"],saved["prefix_sha256"],saved["capacity"])):
            raise ValueError("changed source")
        if not (args.snapshots/f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
            raise FileNotFoundError("required existing four-depth prefix")
    manifest_hash = hashlib.sha256(args.queries.read_bytes()).hexdigest()
    previous = []
    if args.resume:
        previous = [json.loads(s) for s in args.resume.read_text().splitlines()]
        complete = {(r["arm"],r["context"],r["query"]) for r in previous if r["kind"]=="answer"}
        wanted = {(a,i,q["id"]) for a in ("full4","full3") for i in (0,1) for q in queries}
        wanted.update(("shared4096",0,q["id"]) for q in queries)
        if (previous[0]["manifest_sha256"]!=manifest_hash or complete!=wanted or
                not any(r["kind"]=="native_gate" and r["quality"] and r["time_gate"] for r in previous)):
            raise ValueError("unexpected first-run evidence")
    answers = [r for r in previous if r["kind"]=="answer"]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        if previous:
            for row in previous:
                write(**row)
            write(kind="recovery",first_seconds_charged=90,first_sparse_seconds_charged=39,
                  rejected_arm="per_loop4096",earlier_max_logp_change=0.,batch_max_sequential_kl=.005797177087515593)
        else:
            write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,dtype="bfloat16",
                  manifest_sha256=manifest_hash)
        for phase,arms in (("native",("full4",)),("sparse",("shared4096","per_loop4096"))):
            if previous and phase=="native":
                continue
            for i,(name,_,cpu) in enumerate(docs):
                tick = perf_counter()
                bank = prefill(model,source,cpu[:prefix],len(cpu),args.device,snapshot_dir=args.snapshots)
                bank.fixed_width = True
                means = None if phase=="native" else BlockMeans(bank,keys_only=True)
                sync(args.device)
                ready = perf_counter()
                for arm in arms:
                    if previous and i==0 and arm=="shared4096":
                        continue
                    if i==0 and arm!="per_loop4096":
                        write(kind="check",**checks(model,source,bank,means,arm,queries[0],args.device))
                    if arm=="per_loop4096":
                        scored = sequential_questions(model,source,bank,means,queries,args.device,write)
                    else:
                        scored = ((q,batch_forward(model,source,bank,means,arm,q["tail_ids"],args.device)) for q in queries)
                    for q,scores in scored:
                        for label,lp in scores.items():
                            last = lp[-1]
                            row = dict(kind="answer",arm=label,context=i,query=q["id"],gold=q["gold"],foil=q["foil"],
                                       gold_logp=last[q["gold"]].item(),foil_logp=last[q["foil"]].item(),
                                       free_id=last.argmax().item())
                            write(**row)
                            answers.append(row)
                    print("measured",name,arm,round(perf_counter()-tick,1),flush=True)
                del bank,means
                if args.device=="musa":
                    torch.musa.empty_cache()
                duration = perf_counter()-tick+(39 if previous and i==0 else 0)
                write(kind="panel",phase=phase,context=i,seconds=duration,setup_seconds=ready-tick)
                if phase=="sparse" and i==0 and duration>85:
                    write(kind="resource_gate",reason="first sparse panel exceeded 85 seconds")
                    break
            if phase=="native":
                result = summaries(answers,queries)["full4"]
                passed = all(b["native_gate"] for b in result.values())
                elapsed = perf_counter()-start
                write(kind="native_gate",quality=passed,seconds=elapsed,time_gate=elapsed<=120)
                if not passed or elapsed>120:
                    break
        write(kind="complete",seconds=perf_counter()-start+(90 if previous else 0))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","queries","snapshots","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--resume",type=Path,help="preserve the original native panels and the first validated shared panel")
    main(p.parse_args())
