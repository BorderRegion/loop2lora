"""Seal the completed E202 capture whose original final count excluded validation references."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from logit_direction import digest, read


def main(args):
    saved = read(args.log)
    if saved[-1]["kind"]=="complete":
        raise ValueError("Already sealed")
    old_code = args.script.read_bytes().replace(b"(12032,1664)",b"(12032,896)")
    expected = saved[0]["hashes"][str(args.script.resolve())]
    if hashlib.sha256(old_code).hexdigest()!=expected:
        raise ValueError("Unexpected executing source")
    src = read(args.source)
    ref = np.load(args.reference)
    if any(saved[0]["hashes"][str(p)]!=digest(p) for p in (args.source,args.reference)):
        raise ValueError("Source changed")
    checked, positions, size = Counter(), 0, 0
    for r, original in zip(saved[1:],src[1:-1],strict=True):
        if any(r[k]!=original[k] for k in ("domain","i","token_sha","seed","positions","file")):
            raise ValueError("Changed original trajectory identity")
        path = args.scratch/r["file"]
        mask = (ref["domain"]==r["domain"]) & (ref["document"]==r["i"])
        if digest(path)!=r["sha"] or mask.sum()!=r["reference_positions"] or r["reference_error"]>2e-5:
            raise ValueError(f"Unverified {path}")
        checked[r["domain"]] += r["reference_positions"]
        positions += r["positions"]
        size += path.stat().st_size
    if positions!=12032 or checked!=Counter(wiki_test=384,pg19=512,validation=768):
        raise ValueError(f"Incomplete capture {checked}")
    result = dict(kind="complete", positions=positions, checked=sum(checked.values()), checked_by_domain=checked,
                  bytes=size, recovery="verified every captured file and row after final count mismatch",
                  logged_span_seconds=args.span, peak_bytes_upper_bound=26*2**30,
                  sources={str(p):digest(p) for p in (args.script,Path(__file__))})
    with args.log.open("a") as f:
        f.write(json.dumps(result,separators=(",",":"))+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("log","scratch","source","reference","script"):
        p.add_argument(key,type=Path)
    p.add_argument("span",type=float)
    main(p.parse_args())
