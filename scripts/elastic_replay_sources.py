"""Measure earlier, same-input native readouts against an independently recorded generation."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper

from elastic_arrival_gold import Prefix
from elastic_buffered_ingress import kv_digest
from elastic_cdb_open import options
from elastic_frontier_service import REVISION, file_sha
from elastic_ouro_reference import fresh_cache, tensor_sha
from elastic_slo_native import load_native
from elastic_trace_prompts import token_sha


@torch.inference_mode()
def collect(model, row, ids, reference, emit):
    rid, depth = row["row"], row["ouro_depth"]
    sampling = row["mode"] == "sampling"
    model.config.total_ut_steps = model.model.total_ut_steps = depth
    torch.manual_seed(row["seed"])
    torch.musa.manual_seed(row["seed"])
    cache = fresh_cache(depth, len(model.model.layers))
    states, rng = [], []
    def keep_state(module, args, result):
        states.append(result.detach().clone())
    def keep_rng(module, args):
        rng.append(torch.musa.get_rng_state().clone() if sampling else None)
    hidden_hook = model.model.norm.register_forward_hook(keep_state)
    rng_hook = model.register_forward_pre_hook(keep_rng)
    sink = Prefix(ids, [], rid, lambda **r: None)
    try:
        out = model.generate(input_ids=torch.tensor([ids], device="musa"), past_key_values=cache,
                             generation_config=options(model, row, row["output_budget"]),
                             exit_at_step=depth-1, logits_to_keep=1, streamer=sink,
                             return_dict_in_generate=True, output_logits=True)
    finally:
        hidden_hook.remove()
        rng_hook.remove()
    words = out.sequences[0, len(ids):].tolist()
    assert words == sink.words and len(states) == depth*len(words) and len(rng) == len(words)
    assert all(s.shape[1] == (len(ids) if i < depth else 1) for i,s in enumerate(states))
    hashes = [tensor_sha(logits.float()) for logits in out.logits]
    identity = dict(words=words, first_logits_sha=hashes[0],
                    suffix_logits_sha256=sha256("".join(hashes[1:]).encode()).hexdigest(),
                    suffix_kv_sha=kv_digest(cache, len(ids), len(ids)+len(words)-1))
    matches = {key: value == reference[key] for key,value in identity.items()}
    emit(kind="identity", row=rid, seed=row["seed"], mode=row["mode"], depth=depth,
         prompt_sha=token_sha(ids), matches=matches, **identity)
    if not all(matches.values()):
        return
    temp, nucleus = TemperatureLogitsWarper(0.8), TopPLogitsWarper(0.95)
    def distribution(logits):
        return nucleus(None, temp(None, logits.float())).softmax(-1) if sampling else None
    def draw(prob, i, best):
        if sampling:
            torch.musa.set_rng_state(rng[i])
            return int(torch.multinomial(prob, 1))
        return best
    for i,(word,official) in enumerate(zip(words,out.logits,strict=True)):
        terminal = model.lm_head(states[(i+1)*depth-1][:,-1:])[:,-1]
        if not torch.equal(terminal, official) or draw(distribution(terminal), i, int(terminal.argmax())) != word:
            raise ValueError(f"terminal logits or original draw differs at {rid}/{i}")
    emit(kind="draw_checks",row=rid,terminal_count=len(words))

    prefix = ids + words[:-1]
    donors = defaultdict(list)
    for pos,key in enumerate(ids):
        donors[key].append(pos)
    sources = {}
    for i,(key,target) in enumerate(zip(words,words[1:])):
        current = len(ids)+i
        pairs = []
        for pos in donors[key]:
            assert pos < current and prefix[pos] == key
            call = max(0, pos-len(ids)+1)
            col = pos if pos < len(ids) else 0
            for visit in range(depth):
                source = (pos,visit)
                if source not in sources:
                    logits = model.lm_head(states[call*depth+visit][:,col:col+1])[:,-1]
                    values, indices = logits.topk(32)
                    top, scores = indices[0].tolist(), values[0].tolist()
                    best = int(logits.argmax())
                    sources[source] = (logits, distribution(logits), best)
                    emit(kind="source",row=rid,pos=pos,visit=visit+1,key=key,best=best,top=top,scores=scores)
                logits, prob, best = sources[source]
                pairs.append([pos,visit+1,draw(prob, i+1, best),float(logits[0,target])])
        emit(kind="query",row=rid,i=i,pos=current,key=key,target=target,pairs=pairs)
        donors[key].append(current)
    emit(kind="row_complete",row=rid,queries=len(words)-1,sources=len(sources),
         peak_reserved_bytes=torch.musa.max_memory_reserved())


def main(args):
    import torch_musa
    import transformers
    manifest = json.loads(args.manifest.read_bytes())
    tokens = json.loads(args.tokens.read_bytes())
    assert file_sha(args.tokens) == manifest["token_cache_sha256"]
    rows = {r["row"]:r for r in manifest["requests"]}
    references = {r["row"]:r for line in args.gold.read_text().splitlines()
                  if (r:=json.loads(line))["kind"] == "native"}
    with args.output.open("x", buffering=1) as stream:
        def emit(**record):
            stream.write(json.dumps(record, separators=(",",":"), allow_nan=False)+"\n")
        emit(kind="setup",model=REVISION,trace_sha256=file_sha(args.manifest),tokens_sha256=file_sha(args.tokens),
             gold_sha256=file_sha(args.gold),runner_sha256=file_sha(Path(__file__)),
             torch=str(torch.__version__),torch_musa=str(torch_musa.__version__),
             transformers=transformers.__version__,device=torch.musa.get_device_name(0))
        torch.musa.set_per_process_memory_fraction(42*2**30/torch.musa.get_device_properties(0).total_memory)
        model = load_native("ouro",args.model)
        for rid in args.rows:
            ids = tokens[str(rid)]["ouro"]
            assert token_sha(ids) == references[rid]["prompt_sha"] == rows[rid]["models"]["ouro"]["sha256"]
            emit(kind="begin",row=rid,prompt=len(ids),cap=rows[rid]["output_budget"])
            collect(model,rows[rid],ids,references[rid],emit)
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","manifest","tokens","gold","output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("rows", nargs="+", type=int)
    main(parser.parse_args())
