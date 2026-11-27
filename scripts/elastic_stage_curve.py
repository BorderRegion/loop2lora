"""Measure physical loop stages on genuine causal inputs and independently stored KV rows."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import time

import torch

from decode import ContiguousKV, run_token, starts
from elastic_native_probe import make_graph
from huginn_runtime import article_panel, load_model, step


def different(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    dtype = torch.int16 if a.element_size() == 2 else torch.int32
    return int((a.contiguous().view(dtype) != b.contiguous().view(dtype)).sum())


def token_window(args, tokenizer, length):
    (meta, ids), = article_panel(args.data, tokenizer, length+3, 1, 207137)
    return meta, ids[None].to("musa")


def huginn_fixture(model, ids, r, length):
    tr = model.transformer
    depths = (max(1, r//4), r)
    positions = torch.arange(length+4, device="musa")
    cache = ContiguousKV(length+4)
    states = starts(model, length, 4, 207001+length)
    run_token(model, ids[:, :length], states[0], positions[:length], cache, r)
    rows = []
    for j in range(4):
        pos = positions[length+j:length+j+1]
        row = dict(ids=ids[:, length+j:length+j+1], core_in={}, core_out={})
        cache.begin(1)
        embed, _ = model.embed_inputs(row["ids"], cache_position=pos, past_key_values=cache)
        row["embed"] = embed
        h = states[j+1]
        freq = model.freqs_cis.index_select(1,pos)
        for d in range(1,r+1):
            if d in depths:
                row["core_in"][d] = h
            h = step(model,h,embed,freq,d,cache)
            if d in depths:
                row["core_out"][d] = h
        row["coda_in"] = h
        pred = model.predict_from_latents(h,cache_position=pos,past_key_values=cache)
        row["logits"], row["head_in"] = pred.logits, pred.latent_states
        rows.append(row)
    assert set(cache.tensors) == set(range(len(tr.prelude)+r*len(tr.core_block))) | {-1-i for i in range(len(tr.coda))}
    return rows, cache.tensors, depths


def ouro_fixture(model, ids, r, length):
    from transformers.cache_utils import DynamicCache
    core = model.model
    core.total_ut_steps = model.config.total_ut_steps = r
    n = len(core.layers)
    cache = DynamicCache()
    cache.append_new_layers(r*n-1)
    model(ids[:, :length], use_cache=True, past_key_values=cache, exit_at_step=r-1)
    depths = (max(1,r//4),r)
    rows = []
    for j in range(4):
        ins, outs = [], []
        a = core.layers[0].register_forward_pre_hook(lambda mod,args: ins.append(args[0]))
        b = core.norm.register_forward_hook(lambda mod,args,result: outs.append(result))
        token = ids[:,length+j:length+j+1]
        try:
            scores = model(token, use_cache=True, past_key_values=cache, exit_at_step=r-1).logits
        finally:
            a.remove()
            b.remove()
        assert len(ins) == len(outs) == r
        rows.append(dict(ids=token, embed=ins[0], head_in=outs[-1], logits=scores,
                         core_in={d:ins[d-1] for d in depths}, core_out={d:outs[d-1] for d in depths}))
    assert len(cache.layers) == r*n
    buffers = {i:(layer.keys,layer.values) for i,layer in enumerate(cache.layers)}
    return rows, buffers, depths


class DenseBucket:
    """Each physical row has a distinct contiguous KV span. Append costs are timed."""
    def __init__(self, cache, mapping, length, q):
        self.length = length
        self.buffers = {}
        self.truth = {}
        for slot, sources in mapping.items():
            buffers, current = [], []
            for kv in (0,1):
                original = [cache[s][kv] for s in sources]
                h, d = original[0].size(1), original[0].size(3)
                buf = original[0].new_empty(len(sources),h,length+q,d)
                for group, source in enumerate(original):
                    buf[group,:,:length].copy_(source[0,:,:length])
                buf[:,:,length:].fill_(float("nan"))
                buffers.append(buf)
                current.append(torch.cat([source[:,:,length:length+q] for source in original]))
            self.buffers[slot] = buffers
            self.truth[slot] = current

    def update(self, k, v, idx, cache_kwargs=None):
        a,b = self.buffers[int(idx)]
        a[:,:,self.length:].copy_(k)
        b[:,:,self.length:].copy_(v)
        return a,b

    def current_diff(self, groups):
        return sum(different(buf[:groups,:,self.length:], expected[:groups])
                   for slot in self.buffers for buf, expected in zip(self.buffers[slot], self.truth[slot]))


@contextmanager
def native_linears(model):
    # Construction-time row loop. A graph contains the original singleton matmuls.
    changed = []
    try:
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                original = mod.forward
                def forward(x, fn=original):
                    if x.numel() == x.size(-1):
                        return fn(x)
                    rows = x.reshape(-1,1,x.size(-1)).split(1)
                    out = torch.cat([fn(row) for row in rows],dim=0)
                    return out.reshape(*x.shape[:-1],out.size(-1))
                assert "forward" not in mod.__dict__
                mod.forward = forward
                changed.append(mod)
        yield
    finally:
        for mod in changed:
            del mod.forward


def pack_inputs(rows, depths, key, q):
    groups = []
    for d in depths:
        pieces = [row[key][d] if isinstance(row[key],dict) else row[key] for row in rows[:q]]
        groups.append(torch.cat(pieces,dim=1))
    return torch.cat(groups,dim=0).contiguous()


def prepare(model_name, model, stage, rows, cache, depth_pair, length, physical, q):
    groups = physical//q
    depths = [depth_pair[i%len(depth_pair)] for i in range(groups)]
    pos = torch.arange(length,length+q,device="musa")
    mapping = {}
    if model_name=="huginn":
        tr = model.transformer
        npre,ncore = len(tr.prelude),len(tr.core_block)
        if stage=="core":
            mapping = {npre+i:[npre+(d-1)*ncore+i for d in depths] for i in range(ncore)}
        elif stage=="prelude":
            mapping = {i:[i]*groups for i in range(npre)}
        elif stage=="coda":
            mapping = {-i-1:[-i-1]*groups for i in range(len(tr.coda))}
    elif stage=="core":
        ncore = len(model.model.layers)
        mapping = {i:[(d-1)*ncore+i for d in depths] for i in range(ncore)}
    bank = DenseBucket(cache,mapping,length,q)
    keys = dict(core=("core_in","core_out"),coda=("coda_in","logits"),
                prelude=("ids","embed"),head=("head_in","logits"))
    source_key,expected_key = keys[stage]
    x = pack_inputs(rows,depths,source_key,q)
    expected = pack_inputs(rows,depths,expected_key,q)
    if stage=="head":
        def op():
            z = model.lm_head(x)
            return z.to(expected.dtype)
    elif stage=="prelude":
        # Released embed_inputs synchronously inspects padding. The bucket already
        # knows these input IDs and their mask before it captures its static graph.
        mask = model.compile_mask(x,None)
        freq = model.freqs_cis[:,pos]
        def op():
            h = model.transformer.wte(x)
            if model.emb_scale != 1:
                h = h*model.emb_scale
            for i,block in enumerate(model.transformer.prelude):
                h = block(h,freq,torch.tensor(i,dtype=torch.long),mask,bank)
            return h
    elif stage=="coda":
        def op():
            return model.predict_from_latents(x,cache_position=pos,past_key_values=bank).logits
    elif model_name=="huginn":
        if model.config.test_time_noise:
            raise ValueError("this fixture assumes no per-loop injected noise")
        e = pack_inputs(rows,depths,"embed",q)
        freq = model.freqs_cis.index_select(1,pos)
        def op():
            return step(model,x,e,freq,1,bank)
    else:
        core = model.model
        rope = core.rotary_emb(x,pos[None])
        mask = None
        if q>1:
            invalid = torch.arange(length+q,device="musa")[None,:] > pos[:,None]
            mask = x.new_zeros((1,1,q,length+q)).masked_fill_(invalid,torch.finfo(x.dtype).min)
        def op():
            h = x
            for layer in core.layers:
                h = layer(h,attention_mask=mask,past_key_value=bank,cache_position=pos,
                          position_embeddings=rope,current_ut=0,use_cache=True)
            h = core.norm(h)
            core.early_exit_gate(h)
            return h
    return op,expected,bank


def prices(op, expected, bank, live_groups, repeats):
    eager = op()
    torch.musa.synchronize()
    eager_diff = different(eager[:live_groups],expected[:live_groups])
    kv_diff = bank.current_diff(live_groups)
    graph_error = None
    try:
        replay, capture_ms = make_graph(op)
        graph_out = replay()
        graph_diff = different(graph_out[:live_groups],expected[:live_groups])
        graph_kv_diff = bank.current_diff(live_groups)
        modes = dict(eager=op, graph=replay)
    except (RuntimeError, NotImplementedError) as error:
        graph_error = str(error)[:450]
        capture_ms = graph_diff = graph_kv_diff = None
        modes = dict(eager=op)
    times = {m:[] for m in modes}
    for i in range(repeats):
        order = list(modes) if i%2==0 else list(reversed(modes))
        for mode in order:
            a,b = torch.musa.Event(enable_timing=True),torch.musa.Event(enable_timing=True)
            torch.musa.synchronize()
            tick = time.perf_counter()
            a.record()
            modes[mode]()
            b.record()
            torch.musa.synchronize()
            times[mode].append([a.elapsed_time(b),(time.perf_counter()-tick)*1000])
    return dict(output_elements=expected[:live_groups].numel(),eager_output_diff=eager_diff,
                eager_kv_diff=kv_diff,graph_output_diff=graph_diff,graph_kv_diff=graph_kv_diff,
                capture_ms=capture_ms,graph_error=graph_error,event_host_ms=times)


@torch.inference_mode()
def main(args):
    import torch_musa
    if args.model=="huginn":
        model,tokenizer = load_model(args.model_dir,"musa")
    else:
        from ouro_frontier import load_ouro
        model,tokenizer,_ = load_ouro(args.model_dir,"musa")
    cap=42*2**30
    if hasattr(torch.musa,"set_per_process_memory_fraction"):
        torch.musa.set_per_process_memory_fraction(cap/torch.musa.get_device_properties(0).total_memory)
    stages = ["core","prelude","coda","head"] if args.model=="huginn" else ["core","head"]
    if args.core_only:
        stages = ["core"]
    start=time.perf_counter()
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        emit(kind="setup",model=args.model,depth=args.depth,torch=str(torch.__version__),
             torch_musa=str(torch_musa.__version__),device=torch.musa.get_device_name(0),
             input="one published-tokenizer WikiText trajectory; distinct KV allocations per request replica",
             scopes="active stage only, append included, charged gather fallback measured separately",
             widths=args.widths,lengths=args.lengths,policies=args.policies,repeats=args.repeats,stages=stages)
        for length in args.lengths:
            meta,ids = token_window(args,tokenizer,length)
            fixture=huginn_fixture if args.model=="huginn" else ouro_fixture
            rows, cache, depths=fixture(model,ids,args.depth,length)
            emit(kind="fixture",length=length,document=meta,depths=depths,
                 source_kv_bytes=sum(x.numel()*x.element_size() for pair in cache.values() for x in pair))
            for w in args.widths:
                widths = [w]
                if args.padded and w in (2,12,24):
                    widths.append({2:4,12:16,24:32}[w])
                for physical in widths:
                    for q in sorted({1,min(w,4)} if args.blocks else {1}):
                        if w%q or physical%q:
                            continue
                        for stage in stages:
                            if q>1 and stage!="core":
                                continue
                            op,gold,bank = prepare(args.model,model,stage,rows,cache,depths,length,physical,q)
                            for policy in args.policies:
                                if policy=="native_linear" and physical==1:
                                    continue
                                with native_linears(model) if policy=="native_linear" else nullcontext():
                                    result=prices(op,gold,bank,w//q,args.repeats)
                                emit(kind="price",stage=stage,policy=policy,length=length,logical_w=w,
                                     physical_w=physical,kv_rows=physical//q,positions_per_kv=q,
                                     peak_reserved_bytes=torch.musa.max_memory_reserved(),**result)
                                if physical==1 and (result["eager_output_diff"] or result["eager_kv_diff"]):
                                    raise ValueError(f"singleton stage reference failed for {stage}")
                            del op,gold,bank
            del rows,cache
            torch.musa.empty_cache()
        emit(kind="complete",elapsed_s=time.perf_counter()-start,peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=("huginn","ouro"))
    p.add_argument("model_dir",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--data",type=Path,default=Path("../looped-rope-quant/assets/test.parquet"))
    p.add_argument("--depth",type=int,required=True)
    p.add_argument("--lengths",type=int,nargs="+",default=[128,512])
    p.add_argument("--widths",type=int,nargs="+",default=[1,2,4,8,12,16,24,32,48,64])
    p.add_argument("--repeats",type=int,default=21)
    p.add_argument("--policies",nargs="+",choices=("packed","native_linear"),default=["packed"])
    p.add_argument("--blocks",action="store_true")
    p.add_argument("--core-only",action="store_true")
    p.add_argument("--padded",action="store_true")
    main(p.parse_args())
