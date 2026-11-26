"""Measure the physical prompt-depth baselines on three independently drawn long books."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from recurrent_prefill import address_check, build, quality, run_request
from request_budget import prefill


ORDERS=(("native","three","two"),("three","two","native"),("two","native","three"))


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    panel=json.loads(args.panel.read_text())
    if len(panel["books"])!=3 or panel["seed"]!=76001 or json.loads(args.model.read_text())["revision"]!=REV:
        raise ValueError("different books or frozen model")
    address_check()
    model,tok,source=load_ouro(args.ouro,args.device)
    prefix=32704
    cumulative=0.
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")

        write(kind="setup",revision=REV,torch=str(torch.__version__),device=torch.musa.get_device_name(),
              prefix=prefix,address_check=True,seed=panel["seed"])
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok,count=3)):
            ids=cpu.to(args.device)
            if not i:
                compact,first=build(model,source,ids[:1024],1088,"native")
                del compact
                full,logits=prefill(model,source,ids[:1024],1088,"musa_flash",1)
                target=logits[0].float().log_softmax(-1)
                kl=float((target.exp()*(target-first)).sum())
                write(kind="check",kl=kl,top_match=int(target.argmax())==int(first.argmax()))
                if kl>.005 or int(target.argmax())!=int(first.argmax()):
                    raise ValueError("native physical cache target differs")
                del full,logits
            tick=perf_counter()
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),labels=cpu[prefix:].tolist(),
                  arms=ORDERS[i])
            scores,times={},{}
            for arm in ORDERS[i]:
                scores[arm],times[arm]=run_request(model,source,ids,prefix,arm,args.device)
            for arm in ORDERS[i]:
                result=quality(scores[arm],scores["native"],cpu[prefix:])
                write(kind="arm",i=i,arm=arm,**times[arm],**result)
                print(i,arm,round(result["kl"],5),round(result["nll_excess"],4),round(times[arm]["total_s"],3),flush=True)
            elapsed=perf_counter()-tick
            cumulative+=elapsed
            stop=(i==0 and elapsed>82) or (i==1 and cumulative>155)
            write(kind="document_complete",i=i,seconds=elapsed,stop=stop)
            if stop:
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","model","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
