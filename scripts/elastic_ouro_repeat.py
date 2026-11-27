"""Separate successive uninstrumented native generations from changes due to observing one."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from elastic_ouro_reference import Deliveries, config, fresh_cache
from elastic_trace_prompts import token_sha
from ouro_frontier import load_ouro


def fingerprints(cache, prefix):
    layers = []
    for layer in cache.layers:
        for label in ("keys", "values"):
            x = getattr(layer,label)[0].detach().view(torch.int16).cpu().numpy()
            sections = [x[:,:prefix]] + [x[:,i] for i in range(prefix,x.shape[1])]
            layers.append([hashlib.sha256(v.tobytes()).hexdigest() for v in sections])
    return layers


def compare(control, new):
    old_words, old_hashes = control
    words, hashes = new
    common = min(len(old_words),len(words))
    differing = next((i for i in range(common) if old_words[i] != words[i]), None)
    shared_inputs = (differing+1 if differing is not None else common)
    first = None
    changed = 0
    for position in range(shared_inputs):
        for layer, (a,b) in enumerate(zip(old_hashes,hashes,strict=True)):
            if a[position] != b[position]:
                changed += 1
                if first is None:
                    first = dict(input_section="prefill" if position==0 else position,
                                 recurrent_cache_layer=layer//2, part=("K","V")[layer%2])
    return dict(common_input_sections=shared_inputs, first_different_output=differing,
                same_sequence=words==old_words, changed_shared_kv_sections=changed, first_kv_difference=first)


def copy_prefix(cache, depth, nlayer):
    duplicate = fresh_cache(depth,nlayer)
    for i, layer in enumerate(cache.layers):
        duplicate.update(layer.keys.clone(),layer.values.clone(),i)
    return duplicate


def branch_at_prefill(model, row, inputs, count, emit):
    if count < 2:
        raise ValueError("need a generated suffix")
    depth, prefix = row["ouro_depth"], inputs.size(1)
    nlayer = len(model.model.layers)
    default_anchor = None
    for deterministic in (False, True):
        torch.use_deterministic_algorithms(deterministic)
        mode_anchor = None
        try:
            for sample in range(3):
                base = fresh_cache(depth,nlayer)
                torch.manual_seed(row["seed"])
                torch.musa.manual_seed(row["seed"])
                tokens = model.generate(input_ids=inputs,past_key_values=base,logits_to_keep=1,
                                        exit_at_step=depth-1,generation_config=config(model,"greedy",1))
                first = int(tokens[0,-1])
                base_hashes = fingerprints(base,prefix)
                source = ([first],base_hashes)
                if mode_anchor is None:
                    mode_anchor = source
                if default_anchor is None:
                    default_anchor = source
                emit(kind="prefill",deterministic=deterministic,sample=sample,first=first,
                     compared_to_first_same_mode=compare(mode_anchor,source),
                     compared_to_default=compare(default_anchor,source))
                branch_anchor = None
                for fork in range(2):
                    cloned = copy_prefix(base,depth,nlayer)
                    if fingerprints(cloned,prefix) != base_hashes:
                        raise ValueError("a fork started from different prefix bytes")
                    # All prompt input positions are already in this copy. Native generate
                    # receives the original ids plus the first emitted id, with its normal cache slicing.
                    out = model.generate(input_ids=tokens,past_key_values=cloned,logits_to_keep=1,
                                         exit_at_step=depth-1,generation_config=config(model,"greedy",count-1))
                    words = out[0,prefix:].tolist()
                    if len(words)<2 or cloned.get_seq_length()!=prefix+len(words)-1:
                        raise ValueError("native continuation did not consume exactly the uncached suffix")
                    section_hashes = fingerprints(cloned,prefix)
                    item = (words,section_hashes)
                    if branch_anchor is None:
                        branch_anchor = item
                    emit(kind="fork",deterministic=deterministic,sample=sample,fork=fork,words=words,
                         same_prefix_continuation=compare(branch_anchor,item),
                         suffix_digest=hashlib.sha256("".join(h for layer in section_hashes for h in layer[1:]).encode()).hexdigest())
                    del cloned, out
                del base, tokens
        except RuntimeError as exc:
            if not deterministic:
                raise
            emit(kind="deterministic_runtime_error",message=str(exc)[:450])
    torch.use_deterministic_algorithms(False)


@torch.inference_mode()
def main(args):
    import torch_musa
    import transformers
    model,_,_ = load_ouro(args.model_dir, "musa")
    if hasattr(torch.musa,"set_per_process_memory_fraction"):
        torch.musa.set_per_process_memory_fraction(42*2**30 / torch.musa.get_device_properties(0).total_memory)
    row = next(r for r in json.loads(args.manifest.read_text())["requests"] if r["row"]==args.row)
    ids = json.loads(args.tokens.read_text())[str(args.row)]["ouro"]
    assert row["mode"]=="greedy" and token_sha(ids)==row["models"]["ouro"]["sha256"]
    depth = row["ouro_depth"]
    model.model.total_ut_steps = model.config.total_ut_steps = depth
    inputs = torch.tensor([ids],device="musa")
    native = dict(input_ids=inputs, generation_config=config(model,"greedy",args.count),
                  logits_to_keep=1, exit_at_step=depth-1)
    anchors = None
    with args.output.open("x",buffering=1) as out:
        def emit(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        emit(kind="setup",row=row["row"],depth=depth,input_tokens=len(ids),seed=row["seed"],
             torch=str(torch.__version__),musa=str(torch_musa.__version__),transformers=transformers.__version__)
        if args.fork_prefix:
            branch_at_prefill(model,row,inputs,args.count,emit)
            emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())
            return
        for variant in ("clean_first","clean_again","logits_only","observed","clean_last"):
            cache = fresh_cache(depth,len(model.model.layers))
            deliver = Deliveries(ids)
            states, random_states, hooks = [], [], []
            observed = variant=="observed"
            recorded = variant in ("observed","logits_only")
            if observed:
                def on_norm(_, args, value):
                    states.append(value[:,-1:].detach().clone())
                def before_call(_, args):
                    random_states.append(torch.musa.get_rng_state().clone())
                hooks = [model.model.norm.register_forward_hook(on_norm),model.register_forward_pre_hook(before_call)]
            torch.manual_seed(row["seed"])
            torch.musa.manual_seed(row["seed"])
            try:
                result = model.generate(**native, past_key_values=cache,
                                        streamer=None if recorded else deliver,
                                        return_dict_in_generate=recorded, output_logits=recorded)
            finally:
                for hook in hooks:
                    hook.remove()
            generated = result.sequences if recorded else result
            words = generated[0,len(ids):].tolist()
            if not recorded:
                assert deliver.words == words
            hashes = fingerprints(cache,len(ids))
            item = (words,hashes)
            if anchors is None:
                anchors = item
                # The initial experiment kept this complete reference cache alive during replay.
                live_first_cache = cache
            margins = []
            if recorded:
                for x in result.logits:
                    t=x[0].float().topk(2)
                    margins.append([t.indices.tolist(),t.values.tolist()])
            emit(kind="trial",variant=variant,words=words,relative_to_first=compare(anchors,item),
                 aggregate_kv_sha256=hashlib.sha256("".join(h for layer in hashes for h in layer).encode()).hexdigest(),
                 top_two=margins)
            del result, generated, cache, states, random_states
        assert live_first_cache is not None
        emit(kind="complete",peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("model_dir","manifest","tokens","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--row",type=int,required=True)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--fork-prefix",action="store_true")
    main(p.parse_args())
