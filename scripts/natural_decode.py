"""Measure closed-loop decode from real four-depth prompt caches with dynamic or contiguous history."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import DynamicCache

from huginn_runtime import sync
from layer_history import REV, digest
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import FirstLoop, source_ids


class NaturalBank:
    def __init__(self, prefix, capacity):
        self.prefix = prefix
        self.capacity = capacity
        self.pos = prefix
        self.buffers = []
        self.fixed_width = False

    def capture(self, key, value):
        pair = []
        for source in (key, value):
            shape = (1, source.shape[1], self.capacity, source.shape[-1])
            dest = torch.empty(shape, dtype=source.dtype, device="cpu")
            dest[:, :, :self.prefix].copy_(source)
            dest[:, :, self.prefix:].zero_()
            pair.append(dest)
        self.buffers.append(pair)

    def upload(self, device, layers):
        if len(self.buffers) != layers:
            raise ValueError("incomplete prompt cache")
        for pair in self.buffers:
            for i, tensor in enumerate(pair):
                pair[i] = tensor.to(device)

    def update(self, key, value, layer_idx, cache_kwargs):
        k, v = self.buffers[layer_idx]
        k[:, :, self.pos:self.pos+1].copy_(key)
        v[:, :, self.pos:self.pos+1].copy_(value)
        if self.fixed_width:
            return k, v
        return k[:, :, :self.pos+1], v[:, :, :self.pos+1]

    def get_seq_length(self, layer_idx=0):
        return self.pos


def prefill(model, source, ids, limit, device, loops=4, snapshot_dir=None):
    model.model.total_ut_steps = loops
    bank = NaturalBank(len(ids), limit)
    snapshot = None
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True,exist_ok=True)
        key = f"{REV}-{digest(ids)}-{limit}-{loops}-bf16"
        snapshot = snapshot_dir/(key+".pt")
        if snapshot.is_file():
            saved = torch.load(snapshot,map_location="cpu",weights_only=True,mmap=True)
            if saved["key"] != key:
                raise ValueError("unexpected cached prompt")
            bank.buffers = saved["buffers"]
            shape = (1,model.config.num_key_value_heads,limit,
                     model.config.hidden_size//model.config.num_attention_heads)
            if any(len(pair)!=2 or any(t.shape!=shape or t.dtype!=torch.bfloat16 for t in pair)
                   for pair in bank.buffers):
                raise ValueError("unexpected cache tensors")
            bank.upload(device,24*loops)
            return bank
    dense = FirstLoop(len(ids), selected_layers=())

    def collect(module, q, k, v, mask, scaling, **kwargs):
        if module.layer_idx != len(bank.buffers) % 24:
            raise ValueError("unexpected prompt cache order")
        bank.capture(k, v)
        return dense(module, q, k, v, mask, scaling, **kwargs)

    with patch.object(source, "eager_attention_forward", collect):
        _, states, _ = model.model(input_ids=ids[None], attention_mask={"full_attention":None}, use_cache=False)
    if not states[-1][:,-1].isfinite().all():
        raise ValueError("nonfinite prompt")
    del states
    if device == "musa":
        torch.musa.empty_cache()
    if snapshot is not None:
        with NamedTemporaryFile(dir=snapshot_dir,suffix=".partial",delete=False) as f:
            temporary = Path(f.name)
        try:
            torch.save(dict(key=key,buffers=bank.buffers),temporary)
            temporary.replace(snapshot)
        finally:
            temporary.unlink(missing_ok=True)
    bank.upload(device,24*loops)
    return bank


class SparseDecode:
    def __init__(self, native, mode, capacity, heads, device, padded=False,remote_tokens=512):
        self.native = native
        self.mode = mode
        self.positions = torch.arange(capacity, device=device)
        self.heads = torch.arange(heads, device=device)[:, None]
        self.padded = padded
        self.remote_tokens = remote_tokens

    def begin(self, pos):
        self.count = 0
        self.support = {}
        self.local = (pos//16 - 1)*16
        self.end = pos+1
        self.near = torch.cat((self.positions[:16], self.positions[self.local:self.end]))

    def remember(self,layer,prob):
        mass = prob[0,:,0,16:self.local].reshape(prob.shape[1],-1,8).sum(-1)
        blocks = min(self.remote_tokens//8,mass.shape[1])
        block_ids = mass.topk(blocks,dim=-1).indices.sort(-1).values
        far = (16 + block_ids[:,:,None]*8 + self.positions[:8]).flatten(1)
        self.support[layer] = torch.cat((self.near.expand(prob.shape[1],-1),far),dim=1)

    def __call__(self, module, q, k, v, mask, scaling, dropout=0., **kwargs):
        layer = module.layer_idx
        depth = self.count//24 + 1
        self.count += 1
        if mask is not None or dropout or k.shape[2] < self.end or layer != (self.count-1)%24:
            raise ValueError("unexpected decode ordering or shape")
        if not self.padded and k.shape[2] != self.end:
            raise ValueError("unexpected padding in valid-prefix path")
        if depth == 1:
            if self.mode == "recent4" and not self.padded:
                return self.native(module, q, k, v, mask, scaling)
            scores = (q @ k.transpose(-1,-2))*scaling
            if self.padded:
                scores[...,self.end:].fill_(-torch.inf)
            prob = scores.float().softmax(-1)
            if self.mode == "recent4":
                return (prob.to(v.dtype) @ v).transpose(1,2).contiguous(), None
            self.remember(layer,prob)
            return (prob.to(v.dtype) @ v).transpose(1,2).contiguous(), None
        if self.mode == "recent4":
            oldest = max(16,self.local - self.remote_tokens)
            kk = torch.cat((k[:,:,:16],k[:,:,oldest:self.end]), dim=2)
            vv = torch.cat((v[:,:,:16],v[:,:,oldest:self.end]), dim=2)
        else:
            ids = self.support[layer]
            if self.mode == "masked":
                keep = torch.zeros((q.shape[1],k.shape[2]),device=q.device,dtype=torch.bool)
                keep.scatter_(-1,ids,True)
                scores = ((q @ k.transpose(-1,-2))*scaling).masked_fill(~keep[None,:,None],-torch.inf)
                return (scores.float().softmax(-1).to(v.dtype) @ v).transpose(1,2).contiguous(), None
            kk = k[0,self.heads,ids][None]
            vv = v[0,self.heads,ids][None]
        return self.native(module, q, kk, vv, mask, scaling)


def run_arm(model, source, bank, ids, prefix, name, device, reader_override=None,depth_override=None):
    depth = depth_override if depth_override is not None else (3 if name == "full3" else 4)
    reader = None if name in ("full4","full3") else SparseDecode(
        source.eager_attention_forward, name, len(ids), model.config.num_attention_heads, device)
    if reader_override is not None:
        reader = reader_override
    logprobs, times = [], []
    positions = torch.arange(len(ids),device=device)
    with patch.object(source,"eager_attention_forward",reader) if reader else nullcontext():
        for pos in range(prefix,len(ids)-1):
            bank.pos = pos
            sync(device)
            start = perf_counter()
            if reader:
                reader.begin(pos)
            logits = decode(model,bank,ids[pos:pos+1][None],positions[pos:pos+1],depth)
            sync(device)
            times.append(1000*(perf_counter()-start))
            if reader and reader.count != 24*depth:
                raise ValueError("incomplete sparse decoder")
            logprobs.append(logits.float().log_softmax(-1).cpu())
    return torch.stack(logprobs),times


def short_check(model, source, ids, device):
    prefix = 896
    ids = ids[:prefix+3]
    bank = prefill(model,source,ids[:prefix],len(ids),device)
    full,_ = run_arm(model,source,bank,ids,prefix,"full4",device)
    compact,_ = run_arm(model,source,bank,ids,prefix,"selected4",device)
    masked,_ = run_arm(model,source,bank,ids,prefix,"masked",device)
    dynamic = DynamicCache()
    dynamic.append_new_layers(95)
    model.model.total_ut_steps = 4
    model(input_ids=ids[:prefix][None],past_key_values=dynamic,use_cache=True,logits_to_keep=1,exit_at_step=3)
    ref = []
    for pos in range(prefix,len(ids)-1):
        output = model(input_ids=ids[pos:pos+1][None],past_key_values=dynamic,use_cache=True,exit_at_step=3)
        ref.append(output.logits[0,-1].float().log_softmax(-1).cpu())
    ref = torch.stack(ref)
    native_kl = (ref.exp()*(ref-full)).sum(-1).max().item()
    masked_kl = (masked.exp()*(masked-compact)).sum(-1).max().item()
    if not (native_kl < .005 and masked_kl < .005):
        raise ValueError(f"short native or sparse reference mismatch {native_kl}, {masked_kl}")
    return dict(native_max_kl=native_kl,masked_max_kl=masked_kl,steps=len(ref))


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    expected = [json.loads(s) for s in args.reference.read_text().splitlines()]
    if expected[0]["revision"] != REV or expected[-1]["kind"] != "complete":
        raise ValueError("invalid E036 reference")
    documents = {r["name"]:r for r in expected if r["kind"]=="document"}
    model,tok,source = load_ouro(args.ouro,args.device)
    prefix = 32704
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,warmup=7,
              cache_slots=96,remote_tokens=512,dtype="bfloat16",backend="eager")
        for i,(name,offset,cpu_ids) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            if digest(cpu_ids) != documents[name]["token_sha256"] or offset != documents[name]["char_offset"]:
                raise ValueError("natural prompt changed")
            ids = cpu_ids.to(args.device)
            if i == 0:
                write(kind="checks",**short_check(model,source,ids,args.device))
            bank = prefill(model,source,ids[:prefix],len(ids),args.device)
            sync(args.device)
            print("prefilled",name,round(perf_counter()-tick,2),flush=True)
            arms = ["full4","selected4","recent4","full3"]
            if i:
                arms.reverse()
            write(kind="document",i=i,name=name,token_sha256=digest(cpu_ids),char_offset=offset,
                  prefill_and_setup_seconds=perf_counter()-tick,arms=arms)
            predictions = {}
            for arm in arms:
                predictions[arm] = run_arm(model,source,bank,ids,prefix,arm,args.device)
                print("decoded",name,arm,flush=True)
            teacher = predictions["full4"][0]
            labels = cpu_ids[prefix+1:]
            for arm,(lp,times) in predictions.items():
                kl = (teacher.exp()*(teacher-lp)).sum(-1)
                nll = -lp[torch.arange(len(labels)),labels]
                top = lp.argmax(-1)
                for j,ms in enumerate(times):
                    write(kind="token",i=i,j=j,arm=arm,ms=ms,label=int(labels[j]),top=int(top[j]),
                          kl=float(kl[j]),nll=float(nll[j]))
            del bank,predictions
            if args.device == "musa":
                torch.musa.empty_cache()
            duration = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=duration)
            if i==0 and duration>185:
                write(kind="resource_gate",second_document=False)
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
