"""Measure finite causal effects and paid routes through the omitted late-entry pass."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from delayed_secants import attention_history
from depth_bank_readouts import scores
from history_output_adjoint import suffix
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read
from middle_entry import expand, initialize
from midpoint_response import token_digest
from return_head import coda


def tested_masks():
    # The unions share several endpoints. Structure is fixed before observation.
    prefix = [(1 << i)-1 for i in range(9)]
    tail = [255 ^ m for m in prefix]
    single = [1 << i for i in range(8)]
    leave_one = [255 ^ m for m in single]
    return sorted(set(prefix + tail + single + leave_one + [85, 170]))


def execute(model, adapter, freq, bank, masks):
    h = adapter.expand(len(masks), -1, -1).clone()
    for layer, block in enumerate(model.transformer.core_block):
        idx = torch.tensor(len(model.transformer.prelude)+3*len(model.transformer.core_block)+layer)
        for side in range(2):
            bit = 1 << (2*layer + side)
            active = [i for i, m in enumerate(masks) if m & bit]
            if not active:
                continue
            selected = h[active]
            if side == 0:
                with attention_history(expand([bank[layer]], len(active))):
                    output = block.norm_2(block.attn(block.norm_1(selected), freq, idx, None, None)+selected)
            else:
                output = block.norm_4(block.mlp(block.norm_3(selected))+selected)
            h[active] = output
    return h


def native(model, ids, seed):
    e, origin, freq = initialize(model, ids, seed, "musa")
    h, banks = origin, {}
    for depth in range(1, 9):
        with attention_history() as kv:
            h = step(model, h, e, freq, depth)
        if depth >= 4:
            banks[depth] = kv
    with attention_history() as final_bank:
        teacher = coda(model, h, freq)[0]
    return e, origin, freq, banks, final_bank, teacher


def score_pair(logits, lp, labels, pair):
    result = scores(logits, lp, labels)
    ab = logits.gather(1, pair)
    result["margin"] = (ab[:, 0]-ab[:, 1]).tolist()
    return result


def one(model, row, pair, eta):
    ids = torch.tensor(row["tokens"])
    if token_digest(ids) != row["token_sha256"]:
        raise ValueError("token ids changed")
    e, origin, freq, banks, cache, teacher = native(model, ids, row["seed"])
    adapter = model.transformer.adapter(torch.cat((origin, e), -1))
    labels = ids[1:].to(e.device)
    lp = teacher.log_softmax(-1)
    pair_gpu = torch.from_numpy(pair.astype(np.int64)).to(e.device)
    m = {"teacher": score_pair(teacher, lp, labels, pair_gpu)}
    available = {"initial": origin, "prelude": e}
    masks = tested_masks()
    for start in range(0, len(masks), 8):
        part = masks[start:start+8]
        h = execute(model, adapter, freq, banks[4], part)
        for i, mask in enumerate(part):
            available[str(mask)] = h[i:i+1]
    names = list(available)
    for start in range(0, len(names), 8):
        part = names[start:start+8]
        inputs = torch.cat([available[n] for n in part])
        logits = suffix(model, inputs, e, freq, banks, cache)
        for i, name in enumerate(part):
            m[name] = score_pair(logits[i], lp, labels, pair_gpu)
    for here, old in (("initial","late4"), ("255","late5"), ("teacher","native8")):
        for key in ("kl","nll","chosen"):
            if not np.allclose(m[here][key], row["native"][old][key], rtol=0, atol=2e-5):
                raise ValueError(f"reference {old} {key} changed")
    for name, d in (("initial",0), ("255",1), ("teacher",4)):
        if not np.allclose(m[name]["margin"], eta[d,:,0]-eta[d,:,1], rtol=0, atol=3e-5):
            raise ValueError("shortlist margins changed")
    return m


@torch.inference_mode()
def run(args):
    begin = perf_counter()
    ref = read(args.reference)
    docs = [r for r in ref if r["kind"]=="document"]
    if (ref[-1]["kind"] != "complete" or ref[0]["test_sha256"] != digest(args.assets/"test.parquet")
            or ref[-1]["observations_sha256"] != digest(args.observations)
            or [r["index"] for r in docs] != list(range(32))):
        raise ValueError("reference, split or shortlist changed")
    with np.load(args.observations, allow_pickle=False) as f:
        pairs, eta = f["late_ids"][:,:,:2], f["late_eta"][:,:,:,:2]
    model, _ = load_model(args.assets/"huginn", "musa")
    core = model.transformer
    adapter_bytes = 2*core.adapter.weight.numel()
    layer_bytes = []
    for block in core.core_block:
        layer_bytes += [2*(block.attn.Wqkv.weight.numel()+block.attn.proj.weight.numel()),
                        2*sum(p.numel() for p in block.mlp.parameters() if p.ndim == 2)]
    if adapter_bytes != 111513600 or layer_bytes != [223027200, 567705600]*4 or model.config.test_time_noise:
        raise ValueError("underlying physical operations changed")
    with args.output.open("x", buffering=1) as out:
        def emit(**data):
            out.write(json.dumps(data, separators=(",",":"), allow_nan=False)+"\n")
        emit(kind="setup", revision=ref[0]["revision"], wiki_revision=ref[0]["wiki_revision"],
             pg19_sha256=ref[0]["pg19_sha256"], train_sha256=ref[0]["train_sha256"],
             test_sha256=ref[0]["test_sha256"], masks=tested_masks(), adapter_bytes=adapter_bytes,
             sublayer_bytes=layer_bytes, torch=str(torch.__version__), transformers=transformers.__version__,
             device=torch.musa.get_device_name(), protocol_sha256=digest(args.protocol),
             reference_sha256=digest(args.reference), observations_sha256=digest(args.observations),
             script_sha256=digest(Path(__file__)))
        for row in docs:
            i=row["index"]
            metrics = one(model, row, pairs[i], eta[i])
            emit(kind="document", corpus=row["corpus"], index=i, i=row["i"], seed=row["seed"],
                 token_sha256=row["token_sha256"], pair=pairs[i].tolist(), metrics=metrics)
        sync("musa")
        if out.tell() > 9*2**20:
            raise ValueError("archive limit exceeded")
        emit(kind="complete", documents=32, train_positions=1024, held_positions=1024, seconds=perf_counter()-begin)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("assets","reference","observations","protocol","output"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
