"""Test the fixed run-coalescing and row-selection rules on untouched evaluation books."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import recurrent_prefill
from coalesced_refresh import Execution, check_groups
from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from real_row_refresh import native_build
from recurrent_prefill import quality, run_request


ORDERS=(("native","fixed","three","separate"),("native","separate","three","fixed"),
        ("native","three","fixed","separate"))


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    old=read(args.reference)
    gate=json.loads(args.gate.read_text())
    panel=json.loads(args.panel.read_text())
    books={r["name"]:r for r in old if r["kind"]=="document"}
    if (old[0]["revision"]!=REV or gate["revision"]!=REV or "fixed" not in gate["qualifying"] or
            any(abs(b["greedy_speed_vs_fixed"]-1)>.02 for b in gate["books"].values()) or
            panel["seed"]!=76001 or set(books)&set(gate["books"])):
        raise ValueError("different prespecified rule or validation set")
    controls={(r["i"],r["arm"]):r for r in old if r["kind"]=="arm"}
    prefix=old[0]["prefix"]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        probe=check_groups(args.device)
        write(kind="setup",revision=REV,prefix=prefix,rule="fixed",gap=512,keep=8192,seed=panel["seed"],
              check=probe,torch=str(torch.__version__),device=torch.musa.get_device_name())
        if probe["relative"]>.012 or probe["max_abs"]>.025:
            write(kind="complete",seconds=perf_counter()-start,reason="explicit mask mismatch")
            return
        model,tok,source=load_ouro(args.ouro,args.device)
        engine=Execution(args.device,None)
        cumulative=0.
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=3)):
            doc=books[name]
            if (offset,digest(cpu),cpu[prefix:].tolist())!=(doc["char_offset"],doc["token_sha256"],doc["labels"]):
                raise ValueError("different independent evaluation text")
            ids=cpu.to(args.device)
            if not i:
                small,_=native_build(model,source,ids[:1024],1088,"three")
                del small
            tick=perf_counter()
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=doc["token_sha256"],
                  labels=doc["labels"],arms=ORDERS[i])
            predictions,metrics,indices={},{},{}
            with patch.object(recurrent_prefill,"build",engine):
                for a in ORDERS[i]:
                    preds,timing=run_request(model,source,ids,prefix,a,args.device)
                    predictions[a]=preds
                    m=quality(preds,predictions["native"],cpu[prefix:])
                    metrics[a]=m
                    if a in ("native","three"):
                        ref=controls[i,a]
                        if abs(ref["kl"]-m["kl"])>.001 or max(abs(x-y) for x,y in zip(ref["nll"],m["nll"],strict=True))>.02:
                            raise ValueError("different independent baseline")
                    else:
                        indices[a]=engine.last["block_ids"]
                    write(kind="arm",i=i,arm=a,**timing,**m,refresh=engine.last)
                    print(i,a,round(m["kl"],5),round(m["nll_excess"],4),round(timing["total_s"],3),flush=True)
            if indices["fixed"]!=indices["separate"]:
                raise ValueError("execution changed the selected rows")
            comp=quality(predictions["fixed"],predictions["separate"],cpu[prefix:])
            agree=int((predictions["fixed"][1:].argmax(-1)==predictions["separate"][1:].argmax(-1)).sum())
            write(kind="equivalence",i=i,token_kl=comp["token_kl"],top_matches=agree)
            elapsed=perf_counter()-tick
            cumulative+=elapsed
            quality_stop=not i and (metrics["fixed"]["kl"]>.04 or metrics["fixed"]["nll_excess"]>.12)
            resource_stop=(not i and elapsed>96) or (i==1 and cumulative>180)
            write(kind="document_complete",i=i,seconds=elapsed,quality_stop=quality_stop,resource_stop=resource_stop)
            if quality_stop or resource_stop:
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","gate","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
