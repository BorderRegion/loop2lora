"""Run the released, separately merged Ouro mask drafter on verified native prefixes on the CPU."""

import argparse
import copy
import json
import os
from pathlib import Path
import sys

import torch

from elastic_public_drafts import (ANCHORS, AUTHOR_CODE, AUTHOR_WEIGHTS, EXPECTED, MANIFEST, SNAPSHOT,
                                   SNAPSHOT_SHA, TOKENS, collect, digest, draft_batch, load_drafter)


def merge(dr):
    # Preserve the unmodified native model for causal context. Share the frozen
    # head, norms and embeddings; only the 24 sets of seven projections differ.
    merged = copy.copy(dr)
    merged._modules = dr._modules.copy()
    ouro = copy.copy(dr.ouro)
    ouro._modules = dr.ouro._modules.copy()
    ouro.layers = copy.deepcopy(dr.ouro.layers)
    merged.ouro = ouro
    merged.lora = torch.nn.ModuleList([None]*len(ouro.layers))
    sizes = []
    for layer, adapters in zip(ouro.layers,dr.lora,strict=True):
        for name, adapter in adapters.items():
            w = getattr(layer,name).weight
            w.copy_((w.float() + adapter.B.float() @ adapter.A.float()).to(w.dtype))
            sizes.append(w.numel()*w.element_size())
    assert all(a.q_proj.weight.data_ptr() != b.q_proj.weight.data_ptr()
               for a,b in zip(ouro.layers,dr.ouro.layers,strict=True))
    return merged,sum(sizes)


def main(args):
    assert all(os.environ.get(k) == "" for k in ("MUSA_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES"))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(219)
    manifest = json.loads(MANIFEST.read_bytes())
    assert digest(TOKENS) == manifest["token_cache_sha256"] and digest(SNAPSHOT) == SNAPSHOT_SHA
    rows = {r["row"]:r for r in manifest["requests"]}
    refs = json.loads(args.refs.read_bytes())
    assert refs["sources"][str(MANIFEST)] == digest(MANIFEST)
    tokens = json.loads(TOKENS.read_bytes())
    states = torch.load(SNAPSHOT,weights_only=True,mmap=True,map_location="cpu")
    assert states["manifest"] == digest(MANIFEST)
    snap = {s["row"]:s for s in states["states"]}
    selected = args.rows or [int(rid) for rid,ref in refs["rows"].items() if ref["complete"]]
    with args.output.open("x", buffering=1) as f, torch.inference_mode():
        def emit(**r):
            f.write(json.dumps(r,separators=(",",":"))+"\n")
        dr = load_drafter(args)
        merged,weight_bytes = merge(dr)
        emit(kind="setup",author_code=AUTHOR_CODE,author_weights=AUTHOR_WEIGHTS,author_files=EXPECTED,
             refs_sha256=digest(args.refs),snapshot_sha256=SNAPSHOT_SHA,rows=selected,torch=str(torch.__version__),
             merged_projection_bytes=weight_bytes,command=sys.argv,threads=torch.get_num_threads())
        for rid, state in snap.items():
            if rid not in selected:
                continue
            o = rows[rid]
            kv = state["prefix"][-dr.ouro.L:]
            cuts = [o["models"]["ouro"]["tokens"]]*ANCHORS
            roots = [state["words"][0]]*ANCHORS
            un,_ = draft_batch(dr,kv,cuts,roots)
            me,_ = draft_batch(merged,kv,cuts,roots)
            emit(kind="weight_control",row=rid,unmerged=un[0].tolist(),merged=me[0].tolist())
        for rid in selected:
            collect(merged,rows[rid],tokens[str(rid)]["ouro"],refs["rows"][str(rid)],snap.get(rid),emit,
                    context_model=dr.ouro)
        emit(kind="complete",rows=selected)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","author","refs","output"):
        p.add_argument(k,type=Path)
    p.add_argument("rows",type=int,nargs="*")
    main(p.parse_args())
