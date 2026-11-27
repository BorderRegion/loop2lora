"""Check zero transfer through both cache implementations, then score the frozen writers."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from logit_direction import digest, read
from value_transfer import ARMS, Transfer, fixed_model, stream, trajectory
from value_transfer_run import REV, WEIGHTS, check_peak, data, evaluate


@torch.no_grad()
def main(args):
    start = perf_counter()
    cap = read(args.capture)
    if cap[0]["revision"]!=REV or cap[0]["merged_sha"]!=WEIGHTS or cap[-1]["positions"]!=12032:
        raise ValueError("Changed model or panel")
    zero = []
    with fixed_model(args) as model:
        net = Transfer("musa")
        gains = cap[0]["gains"]
        for rec in cap[1:-1]:
            if rec["i"]!=0 or rec["domain"] not in ("wiki_test","pg19"):
                continue
            x = data(model,rec,args.scratch)
            e,h = x["e"][None,:9],x["h"][None,:9]
            base = trajectory(model,net,"base",h,e,gains)
            serial, cache = stream(model,net,"base",h,e,gains)
            for arm in ARMS:
                z = trajectory(model,net,arm,h,e,gains)
                actual, stored = stream(model,net,arm,h,e,gains)
                if not torch.equal(base,z) or not torch.equal(serial,actual) or cache.bytes()!=stored.bytes():
                    raise ValueError(f"Zero transfer changed a same-shape baseline: {arm}")
                zero.append(dict(domain=rec["domain"],arm=arm,positions=e.shape[1],native_equal=True,
                                 stream_equal=True,cache_bytes=stored.bytes(),rewrites=stored.rewrites))
        if len(zero)!=6:
            raise ValueError("Missing zero-gate check")
        with (args.out/"zero.json").open("x") as f:
            json.dump(dict(checks=zero,seconds=perf_counter()-start,peak_bytes=check_peak(30),
                           source_sha=digest(Path(__file__)),protocol_sha=digest(args.protocol)),f,indent=2)
        evaluate(args,model,cap,start)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","checkpoint","capture","scratch","reference","protocol","out"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
