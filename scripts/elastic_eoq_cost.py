"""Bounded, read-only startup calibration of the attention operator used in the serving comparison."""

from statistics import median
import signal
from time import perf_counter_ns

import torch

from elastic_eoq_read import make_plans, read_rows
from elastic_ouro_bucket import OuroStore


class CalibrationDeadline(Exception):
    pass


def calibration(model, source, layout, emit, bank, prefix_lengths, previous=None):
    torch.musa.synchronize()
    begin = perf_counter_ns()
    samples = dict(previous["samples"]) if previous else {}
    profiles = dict(previous["profiles"]) if previous else {}
    if previous and (previous["layout"] != layout or previous["device"] != torch.musa.get_device_name(0)):
        raise ValueError("cannot reuse a different device or attention layout")
    cells_before = len(samples)
    targets = ((1, 3), (1, 8)) if previous else ((2, 3), (2, 8), (1, 3), (1, 8))
    soft_ns = 640_000_000 if previous else 3_000_000_000
    def stop(*_):
        raise CalibrationDeadline()
    def headroom():
        if perf_counter_ns()-begin > soft_ns:
            stop()
    old = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, .765 if previous else 3.45)
    interrupted = False
    try:
        # The same head-major values as the serving prefixes, in the engine's routed KV layout.
        # Repeating source positions only fills the price fixture; no live KV is overwritten.
        capacity = 528
        slots = max(n for n, width in targets)
        scratch = OuroStore(model, [capacity]*slots, 4)
        local = torch.arange(capacity, device=bank.keys.device)
        source_offsets = torch.cat([local % prefix_lengths[s]+bank.base_offsets[4*s+d]
                                    for s in range(slots) for d in range(4)])
        for dst, src in ((scratch.keys, bank.keys), (scratch.values, bank.values)):
            source_layers = src.view(24, bank.stage_stride, *src.shape[1:])
            dst.view(24, scratch.stage_stride, *dst.shape[1:]).copy_(source_layers.index_select(1, source_offsets))
        module = model.model.layers[0].self_attn
        like = model.model.embed_tokens.weight
        pool = torch.musa.graph_pool_handle()

        def measure(n, width, visits, length):
            key = f"{n}/{width}/{visits[0]}-{visits[-1]}/{length}"
            if key in samples:
                return samples[key]["median_ns"]
            headroom()
            groups, origins, lens = [], [], []
            for s in range(n):
                for depth in visits:
                    pos = len(lens)
                    groups.append(tuple(range(pos, pos+width)))
                    lens.extend(range(length-width+1, length+1))
                    origins.extend([scratch.base_offsets[s*4+depth]]*width)
            bases = torch.tensor(origins, device=like.device)
            layer_bases = [bases+j*scratch.stage_stride for j in range(24)]
            plans = make_plans(groups, lens, like, layout == "width_groups")
            queries = [like[i].reshape(1, -1, 1, model.config.head_dim) for i in range(len(lens))]
            dest = like.new_empty(len(lens), 1, like.shape[-1])
            graph = torch.musa.MUSAGraph()
            torch.musa.synchronize()
            with torch.musa.graph(graph, pool=pool):
                for base in layer_bases:
                    out = read_rows(source.eager_attention_forward, module, plans, queries,
                                    scratch.keys, scratch.values, base)
                    torch.cat(out, out=dest)
            graph.replay()
            torch.musa.synchronize()
            intervals = []
            for _ in range(20):
                headroom()
                start, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                intervals.append(round(start.elapsed_time(end)*1e6))
            samples[key] = dict(event_ns=intervals, median_ns=median(intervals))
            return samples[key]["median_ns"]

        for n, width in targets:
            profile = []
            for length in (384, 528):
                shallow = measure(n, width, (0,), length)
                all_loops = measure(n, width, (0, 1, 2, 3), length)
                deep = measure(n, 8, (1, 2, 3), length)
                profile.append(dict(length=length, narrow_ns=max(0, all_loops-shallow), wide_ns=deep))
            profiles[f"{n}x{width}"] = profile
    except CalibrationDeadline:
        interrupted = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        torch.musa.synchronize()
        elapsed = perf_counter_ns()-begin
        emit(kind="calibration_clock", elapsed_ns=elapsed, interrupted=interrupted,
             profiles=sorted(profiles), intervals=len(samples), new_cells=len(samples)-cells_before)
    return dict(layout=layout, model_revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
                profiles=profiles, samples=samples, elapsed_ns=elapsed, interrupted=interrupted,
                device=torch.musa.get_device_name(0),
                configuration="24 distinct layer spans per replay, 20 device samples per cell, "
                              "two endpoint contexts, cloned/repeated native prefill KV, read-only grouped operator")
