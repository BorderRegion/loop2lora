"""Acquire published native EOS lengths and per-depth proposals on each true causal prefix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from elastic_buffered_ingress import kv_digest
from elastic_cdb_open import options
from elastic_frontier_service import REVISION, file_sha
from elastic_ouro_reference import fresh_cache, sample_logits, tensor_sha
from elastic_slo_native import load_native
from elastic_trace_prompts import token_sha


class Prefix:
    def __init__(self, prompt, first, row, emit):
        self.prompt = prompt
        self.words = list(first)
        self.started = False
        self.row = row
        self.emit = emit

    def put(self, value):
        if not self.started:
            if value.reshape(-1).tolist() != self.prompt:
                raise ValueError("published generation received a different prompt")
            self.started = True
            return
        self.words.append(int(value))
        if len(self.words) % 64 == 0:
            self.emit(kind="prefix", row=self.row, words=self.words)

    def end(self):
        pass


@torch.inference_mode()
def collect(model, row, ids, state, limit, emit):
    rid, depth = row["row"], row["ouro_depth"]
    model.config.total_ut_steps = model.model.total_ut_steps = depth
    torch.manual_seed(row["seed"])
    torch.musa.manual_seed(row["seed"])
    cache = fresh_cache(depth,len(model.model.layers))
    first = []
    if state is not None:
        if state["prompt_sha"] != token_sha(ids) or len(state["prefix"]) != depth*len(model.model.layers):
            raise ValueError("snapshot prompt or loop caches do not match request")
        for i,(k,v) in enumerate(state["prefix"]):
            cache.update(k.to("musa"),v.to("musa"),i)
        torch.musa.set_rng_state(state["first_rng"])
        first = state["words"][:1]
    inputs = ids+first
    count = min(row["output_budget"],limit) if limit is not None else row["output_budget"]
    if state is not None:
        count = len(state["words"])
    sink = Prefix(inputs,first,rid,emit)
    states, rng = [], []
    def remember_hidden(_, args, out):
        states.append(out[:,-1:].detach().clone())
    def remember_rng(_, args):
        rng.append(torch.musa.get_rng_state().clone() if row["mode"] == "sampling" else None)
    hidden_hook = model.model.norm.register_forward_hook(remember_hidden)
    rng_hook = model.register_forward_pre_hook(remember_rng)
    try:
        out = model.generate(input_ids=torch.tensor([inputs],device="musa"),past_key_values=cache,
                             generation_config=options(model,row,count-len(first)),exit_at_step=depth-1,
                             logits_to_keep=1,streamer=sink,return_dict_in_generate=True,output_logits=True)
    finally:
        hidden_hook.remove()
        rng_hook.remove()
    words = out.sequences[0,len(ids):].tolist()
    if words != sink.words or len(states) != depth*len(out.logits) or len(rng) != len(words)-len(first):
        raise ValueError("wrong number of native words, states or random draws")
    # Preserve native-generated IDs if projection or a watchdog fails later.
    emit(kind="prefix",row=rid,words=words)
    row_reads, row_margins, hashes = [], [], []
    for i, (word,official) in enumerate(zip(words[len(first):],out.logits,strict=True)):
        choices, margins = [], []
        for visit in range(depth):
            logits = model.lm_head(states[i*depth+visit])[:,-1]
            choices.append(sample_logits(logits,row["mode"],rng[i]))
            top = logits.float().topk(2).values[0].tolist()
            margins.append(top[0]-top[1])
        if choices[-1] != word or not torch.equal(logits,official):
            raise ValueError(f"terminal logits or draw differ for {rid} at {i+len(first)}")
        hashes.append(tensor_sha(official.float()))
        if i+len(first) > 0:
            row_reads.append(choices)
            row_margins.append(margins)
    kv = kv_digest(cache,len(ids),len(ids)+len(words)-1)
    if state is not None and (hashes != state["suffix_logits_sha"] or words != state["words"]
                              or kv != state["suffix_kv_sha"]):
        raise ValueError("restored words, all suffix logits or newly valid KV differ from paid stream")
    stops = model.generation_config.eos_token_id
    eos = words[-1] in (stops if isinstance(stops,list) else [stops])
    if len(words) < count and not eos:
        raise ValueError("unexpected early termination of published generation")
    emit(kind="native",row=rid,depth=depth,mode=row["mode"],seed=row["seed"],prompt_sha=token_sha(ids),
         words=words,reads=row_reads,margins=row_margins,first_logits_sha=state["first_logits_sha"] if first else hashes[0],
         suffix_logits_sha256=sha256("".join(hashes if first else hashes[1:]).encode()).hexdigest(),
         suffix_kv_sha=kv,snapshot_verified=state is not None,terminal_logits_and_draws=len(hashes),
         stop="eos" if eos else "cap" if len(words)==row["output_budget"] else "lower_bound",
         complete=eos or len(words)==row["output_budget"])


def main(args):
    import torch_musa
    import transformers
    manifest = json.loads(args.manifest.read_bytes())
    if file_sha(args.tokens) != manifest["token_cache_sha256"]:
        raise ValueError("changed input token cache")
    rows = {r["row"]:r for r in manifest["requests"]}
    tokens = json.loads(args.tokens.read_bytes())
    states = {}
    if args.snapshot:
        if not args.snapshot_sha or file_sha(args.snapshot) != args.snapshot_sha:
            raise ValueError("incorrect snapshot")
        s = torch.load(args.snapshot,weights_only=True,mmap=True,map_location="cpu")
        if s["manifest"] != file_sha(args.manifest) or s["revision"] != REVISION:
            raise ValueError("snapshot belongs to another model or trace")
        states = {r["row"]:r for r in s["states"]}
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",model=REVISION,trace_sha256=file_sha(args.manifest),tokens_sha256=file_sha(args.tokens),
             snapshot_sha256=args.snapshot_sha,torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__,device=torch.musa.get_device_name(0))
        torch.musa.set_per_process_memory_fraction(42*2**30/torch.musa.get_device_properties(0).total_memory)
        model = load_native("ouro",args.model)
        for spec in args.rows:
            rid,sep,limit = spec.partition("/")
            rid = int(rid)
            ids = tokens[str(rid)]["ouro"]
            if token_sha(ids) != rows[rid]["models"]["ouro"]["sha256"]:
                raise ValueError("changed native tokens")
            emit(kind="begin",row=rid,input_tokens=len(ids),cap=rows[rid]["output_budget"])
            collect(model,rows[rid],ids,states[rid] if args.snapshot else None,int(limit) if sep else None,emit)
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","manifest","tokens","output"):
        p.add_argument(name,type=Path)
    p.add_argument("rows",nargs="+",help="an arrival row, optionally followed by /output_limit")
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--snapshot-sha")
    main(p.parse_args())
