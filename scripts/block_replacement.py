"""Rank deep prompt refreshes by the exact effect of substituting an earlier KV block."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import request_budget
from core_depth_report import read
from history_rows import install
from huginn_runtime import sync
from layer_history import REV, digest
from observable_history import decode_path, passes
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from recurrent_prefill import quality


BLOCK, KEEP = 64, 8192
LAYERS = (3, 7, 11, 15, 19, 23)
METHODS = ("recent", "activity_token", "activity_block", "mass", "drop", "replace", "deep_replace")


def block_responses(q, old, current, at, block):
    """Swap or delete one block while keeping the query and the other current entries fixed."""
    h, queries, d = q.shape
    n = current[0].shape[1]
    blocks = n // block
    mask = torch.arange(n, device=q.device)[None, :] > at[:, None]
    def logits(keys):
        return ((q @ keys.transpose(1, 2)).float() * d**-.5).masked_fill(mask, -torch.inf)
    scores = logits(current[0])
    norm = scores.logsumexp(-1, keepdim=True)

    def contributions(s, values):
        weights = (s - norm).exp().reshape(h, queries, blocks, block).transpose(1, 2)
        sums = weights @ values.reshape(h, blocks, block, d).float()
        return weights.sum(-1, keepdim=True), sums

    m, u = contributions(scores, current[1])
    prev_m, prev_u = contributions(logits(old[0]), old[1])
    output = u.sum(1, keepdim=True)
    # Sum other blocks directly to keep almost-unit sink probabilities well-conditioned.
    zero = torch.zeros_like(m[:, :1])
    left = torch.cat((zero, m[:, :-1].cumsum(1)), 1)
    right = torch.cat((m[:, 1:].flip((1,)).cumsum(1).flip((1,)), zero), 1)
    other = left + right
    replacement = (prev_u - u - (prev_m - m) * output) / (other + prev_m).clamp_min(1e-20)
    removal = (m * output - u) / other.clamp_min(1e-20)
    # For a nearly exclusive block, subtracting its contribution from the output loses the rest.
    dominant = m > .5
    rest_values = u.masked_fill(dominant, 0).sum(1, keepdim=True)
    removal = torch.where(dominant, rest_values / other.clamp_min(1e-20) - output, removal)
    replacement = torch.where(dominant, (rest_values+prev_u)/(other+prev_m).clamp_min(1e-20) - output,
                              replacement)
    return output, m, removal, replacement


def check_responses():
    generator = torch.Generator().manual_seed(79001)
    q, k1, k2, v1, v2 = [torch.randn(2, rows, 8, generator=generator) for rows in (3, 12, 12, 12, 12)]
    q[0, :, 0] = 5
    k2[0, 0, 0] = 11
    at = torch.tensor([6, 9, 11])
    output, _, drop, replace = block_responses(q, (k1, v1), (k2, v2), at, 3)
    mask = torch.arange(12)[None, :] > at[:, None]
    max_error = 0.
    for b in range(4):
        ix = slice(3 * b, 3 * b + 3)
        for mode in ("drop","replace"):
            k, v = k2.clone(), v2.clone()
            if mode == "replace":
                k[:, ix], v[:, ix] = k1[:, ix], v1[:, ix]
            logits = (q @ k.transpose(1, 2)) * 8**-.5
            logits.masked_fill_(mask, -torch.inf)
            if mode == "drop":
                logits[:, :, ix] = -torch.inf
            change = logits.softmax(-1) @ v - output[:, 0]
            fast = (drop if mode == "drop" else replace)[:, b]
            max_error = max(max_error, float((change - fast).abs().max()))
    if max_error > 2e-6:
        raise ValueError("block replacement does not reproduce explicit softmax")
    return max_error


def trace_prompt(model, source, ids, capacity):
    n = len(ids)
    at = torch.linspace(n-2048, n-2, 16, device=ids.device).round().long()
    q, ends = {}, []
    count = 0
    def capture(module, query, key, val, mask, scaling, **kwargs):
        nonlocal count
        depth, l = divmod(count, 24)
        count += 1
        if depth in (1, 2) and l in LAYERS:
            q[depth, l] = query[0, :, at].contiguous()
        return original(module, query, key, val, mask, scaling, **kwargs)

    def save_end(module, inputs, output):
        if len(ends) < 2:
            ends.append(output[0].detach())

    original = request_budget.fused
    hook = model.model.norm.register_forward_hook(save_end)
    try:
        with patch.object(request_budget, "fused", capture):
            bank, _ = request_budget.prefill(model, source, ids, capacity, "musa_flash", 1)
    finally:
        hook.remove()
    if count != 96 or len(q) != 2*len(LAYERS) or len(ends) != 2:
        raise ValueError("missing earlier-loop information")
    activity = (ends[1].float()-ends[0].float()).norm(dim=-1)/ends[1].float().norm(dim=-1).clamp_min(1e-8)
    return bank, q, at, activity


def rank_blocks(bank, q, positions, activity, device):
    n, blocks = bank.prefix, bank.prefix // BLOCK
    scores = {"recent": torch.arange(blocks, device=device).float(),
              "activity_block": activity.reshape(blocks, BLOCK).mean(-1)}
    times = {}
    for depth in (1, 2):
        sync(device)
        start = perf_counter()
        mass, drop, replace = [torch.zeros(blocks, device=device) for _ in range(3)]
        for l in LAYERS:
            old = [x[0, :, :n] for x in bank.buffers[(depth-1)*24+l]]
            current = [x[0, :, :n] for x in bank.buffers[depth*24+l]]
            output, m, deletion, exchange = block_responses(q[depth, l], old, current, positions, BLOCK)
            size = output.square().sum(-1).clamp_min(1e-8)
            mass += m[..., 0].mean((0, 2))
            drop += (deletion.square().sum(-1)/size).mean((0, 2))
            replace += (exchange.square().sum(-1)/size).mean((0, 2))
        sync(device)
        times[str(depth+1)] = perf_counter() - start
        if depth == 1:
            scores.update(mass=mass, drop=drop, replace=replace)
        else:
            scores["deep_replace"] = replace
    if not all(torch.isfinite(v).all() for v in scores.values()):
        raise ValueError("nonfinite replacement score")
    masks, compact = {}, {}
    for method in METHODS:
        small = activity if method == "activity_token" else scores[method]
        fixed = BLOCK if method == "activity_token" else 1
        count = KEEP if method == "activity_token" else KEEP // BLOCK
        valid = small[fixed:-fixed]
        chosen = valid.topk(count-2*fixed).indices + fixed
        chosen = torch.cat((torch.arange(fixed, device=device), chosen,
                            torch.arange(len(small)-fixed,len(small),device=device))).sort().values
        mask = torch.zeros_like(small, dtype=torch.bool)
        mask[chosen] = True
        if method != "activity_token":
            mask = mask.repeat_interleave(BLOCK)
        if int(mask.sum()) != KEEP:
            raise ValueError("unequal refresh rows")
        masks[method] = mask
        compact[method] = chosen.tolist()
    return masks, compact, {k:v.tolist() for k,v in scores.items()}, times


def install_selected(bank, exact, selected):
    end = bank.prefix-1
    mask = selected[:end][None, None, :, None]
    for l in range(24):
        for c in (0, 1):
            base = bank.buffers[24+l][c][:, :, :end]
            target = bank.buffers[48+l][c][:, :, :end]
            torch.where(mask, exact[l][c].to(base.device), base, out=target)
            bank.buffers[72+l][c][:, :, :end].copy_(target)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    check = check_responses()
    base = read(args.reference)
    controls = {(r["i"],r["arm"]):r for r in base if r["kind"]=="arm"}
    docs = {r["name"]:r for r in base if r["kind"]=="document"}
    model,tok,source = load_ouro(args.ouro,args.device)
    n = base[0]["prefix"]
    if base[0]["revision"] != REV or n % BLOCK or n <= KEEP:
        raise ValueError("different prompt geometry")
    schedule = METHODS
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        write(kind="setup",revision=REV,prefix=n,block=BLOCK,keep=KEEP,layers=LAYERS,queries=16,
              cpu_max_error=check,torch=str(torch.__version__),device=torch.musa.get_device_name())
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            doc = docs[name]
            if (offset,digest(cpu),cpu[n:].tolist()) != (doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different continuation")
            ids = cpu.to(args.device)
            arms = ("native","three","two",*schedule)
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=doc["labels"],arms=arms)
            bank,q,positions,activity = trace_prompt(model,source,ids[:n],len(ids))
            masks,chosen,score,timing = rank_blocks(bank,q,positions,activity,args.device)
            write(kind="ranking",i=i,indices=chosen,block_scores=score,rank_times_s=timing,query_positions=positions.tolist())
            exact = [[x[:,:,:n-1].cpu() for x in pair] for pair in bank.buffers[48:72]]
            results = {}
            for a in arms:
                if a in ("two","three"):
                    install(bank,None,a,None,args.device)
                elif a in METHODS:
                    install_selected(bank,exact,masks[a])
                outputs = decode_path(model,source,bank,ids,args.device)
                if a == "native":
                    teacher = outputs
                metric = quality(outputs,teacher,cpu[n:])
                results[a] = metric
                write(kind="arm",i=i,arm=a,**metric)
                if a in ("native","three","two"):
                    prior = controls[i,a]
                    if abs(prior["kl"]-metric["kl"])>.001 or max(abs(x-y) for x,y in zip(
                            metric["nll"],prior["nll"],strict=True))>.02:
                        raise ValueError("different original control")
                print(i,a,round(metric["kl"],5),round(metric["nll_excess"],4),flush=True)
            elapsed = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=elapsed)
            if not i:
                best = min(results[a]["kl"] for a in METHODS[:-2])
                omit = not (passes(results["replace"]) or passes(results["deep_replace"])) and results["replace"]["kl"]>.8*best
                schedule = tuple(a for a in METHODS if not (omit and a in ("drop","activity_block")))
                write(kind="decision",second=schedule,stop=elapsed>128)
                if elapsed>128:
                    break
            del bank,exact,q,activity,masks
            torch.musa.empty_cache()
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
