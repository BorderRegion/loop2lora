"""Compare key-only mass correction to widening the block working set or adding a full scan."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from evaluate import metrics
from independent_history import natural_documents,native
from layer_history import Layout,REV,digest
from ouro_frontier import load_ouro
from paired_history import Reader


# Tuple entries specify complete scans, retained far blocks, and key-only probes.
ARMS = {"two_mass8":(2,1,8),"two_top256":(2,32,0),"one_top256":(1,32,0),
        "one_top512":(1,64,0),"one_mass8":(1,1,8),"one_mass256":(1,32,8)}


def contacts(position,anchors,blocks,probes):
    n = position+1
    remote = max(0,(position//16-2)*16)
    kept = n-remote+min(remote,blocks*8)
    sample_keys = probes if remote>blocks*8 else 0
    return dict(full=anchors*n,kept=(4-anchors)*kept,sample_keys=(4-anchors)*sample_keys)


def traffic(geometry):
    fixed = 4*geometry["core_matrix_bytes"]+geometry["head_bytes"]
    per_position = geometry["kv_bytes_per_loop_per_position"]
    costs = {}
    for name,spec in ARMS.items():
        ns = [contacts(p,*spec) for p in range(896,1024)]
        counts = {k:sum(n[k] for n in ns) for k in ns[0]}
        end = contacts(32767,*spec)
        pairs = end["full"]+end["kept"]+end["sample_keys"]/2
        costs[name] = dict(tail_per_physical_layer_head=counts,points_at_32k=end,
                           ideal_bytes_32k=fixed+per_position*pairs)
    return costs


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    prior = [json.loads(s) for s in args.reference.read_text().splitlines()]
    geometry = json.loads(args.ouro_reference.read_text().splitlines()[0])
    if prior[-1]["kind"]!="complete" or prior[0]["revision"]!=REV or geometry["revision"]!=REV:
        raise ValueError("incomplete or changed reference")
    expected = {(r["corpus"],r["i"],r["arm"]):r for r in prior if r["kind"]=="article"}
    desc = {(r["corpus"],r["i"]):r for r in prior if r["kind"]=="document"}
    model,tok,source = load_ouro(args.ouro,args.device)
    layout = Layout(1024,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,arms=ARMS,traffic=traffic(geometry),torch=str(torch.__version__))
        for dn,(c,i,ids,meta) in enumerate(natural_documents(args,tok)):
            origin = desc[c,i]
            if (origin["token_sha256"],origin["metadata"])!=(digest(ids),meta):
                raise ValueError("changed article")
            write(**origin)
            x,labels = ids[:-1][None].to(args.device),ids[-128:].to(args.device)
            logits = native(model,x,128)
            teacher = logits["native4"].log_softmax(-1)
            for name,l in logits.items():
                scores = metrics(l.log_softmax(-1),teacher,labels)
                if max(abs(v-expected[c,i,name][k]) for k,v in scores.items())>1e-5:
                    raise ValueError("changed native reference")
                write(kind="article",corpus=c,i=i,arm=name,**scores)
            for name,(anchors,blocks,probes) in ARMS.items():
                read = Reader(layout,"mass_only" if probes else "top_two",634000+dn*1000,False,
                              hot_blocks=blocks,full_depths=(1,3) if anchors==2 else (1,))
                with patch.object(source,"eager_attention_forward",read):
                    _,states,_ = model.model(input_ids=x,use_cache=False)
                if read.visits!=[4]*24 or read.memory:
                    raise ValueError("incomplete read schedule")
                lp = model.lm_head(states[-1][:,-128:]).float().log_softmax(-1)
                scores = metrics(lp,teacher,labels)
                write(kind="article",corpus=c,i=i,arm=name,**scores)
                if name=="two_mass8" and max(abs(v-expected[c,i,"mass_only"][k]) for k,v in scores.items())>1e-5:
                    raise ValueError("key-only path does not reproduce E034")
            print("scored",c,i,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","assets","texts","panel","earlier","recent","reference","ouro_reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
