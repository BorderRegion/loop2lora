"""Audit context-copy entry opportunities on already verified generated continuations."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def copied(history,cap):
    for width in range(min(4,len(history)),0,-1):
        for start in range(len(history)-width-1,-1,-1):
            if history[start:start+width]==history[-width:]:
                return history[start+width:start+width+cap]
    return []


def common(a,b,limit):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if i<limit and x!=y),min(len(a),len(b),limit))


def trajectory(prefix,words,cap):
    sequence=prefix+words
    start=len(prefix)+1
    n=len(sequence)-start
    hits=[]
    oracle=[]
    for pos in range(start,len(sequence)):
        target=sequence[pos:pos+cap]
        proposals=copied(sequence[:pos],cap)
        hits.append(common(proposals,target,cap))
        # Every 1-4 token suffix ends with this token. Grant the best historical
        # occurrence, even when continued copying overlaps its own predicted tail.
        oracle.append(max((common(sequence[j+1:j+1+cap],target,cap) for j in range(pos-1)
                           if sequence[j]==sequence[pos-1]),default=0))
    if any(a>b for a,b in zip(hits,oracle)):
        raise ValueError("copy oracle missed an actual proposal")
    def min_passes(matches):
        steps=[0]*(n+1)
        for i in reversed(range(n)):
            # Grant a correct free token either before or after the copied run.
            jump=min(n-i,1+max(matches[i],matches[i+1] if i+1<n else 0))
            steps[i]=1+min(steps[i+1:i+jump+1])
        return steps[0]
    return dict(outputs_after_first=n,copy_matches=hits,oracle_matches=oracle,
                optimistic_recency_passes=min_passes(hits),oracle_min_entry_passes=min_passes(oracle))


def main(args):
    raw=args.manifest.read_bytes()
    manifest=json.loads(raw)
    inputs=args.tokens.read_bytes()
    if hashlib.sha256(inputs).hexdigest()!=manifest["token_cache_sha256"]:
        raise ValueError("copy analysis requires recorded native prompt IDs")
    ids=json.loads(inputs)
    panels=[]
    for path in args.logs:
        payload=path.read_bytes()
        raw_log=gzip.decompress(payload) if path.suffix==".gz" else payload
        records=[json.loads(s) for s in raw_log.splitlines()]
        if records[-1]["kind"]!="complete" or records[0]["manifest_sha256"]!=hashlib.sha256(raw).hexdigest():
            raise ValueError("incomplete or unrelated source")
        series={}
        for r in records:
            if r["kind"]=="group":
                series.update({rid:g["words"] for rid,g in zip(r["rows"],r["reference"],strict=True)})
            if r["kind"]=="served":
                series[r["row"]]=r["words"]
        if records[0].get("slots") and set(series)!={r["row"] for r in records if r["kind"]=="audit" and r["matched"]}:
            raise ValueError("missing native verification of copy source")
        if not series:
            raise ValueError("source has no independently generated continuation")
        clients=[dict(row=rid,**trajectory(ids[str(rid)]["ouro"],words,args.cap)) for rid,words in series.items()]
        panels.append(dict(file=path.name,sha256=hashlib.sha256(payload).hexdigest(),requests=len(clients),
                           final_positions=sum(c["outputs_after_first"] for c in clients),
                           recency_matched_lengths=dict(Counter(n for c in clients for n in c["copy_matches"])),
                           oracle_min_entry_passes=sum(c["oracle_min_entry_passes"] for c in clients),clients=clients))
    with args.output.open("x") as f:
        json.dump(dict(model="ouro",copy_cap=args.cap,manifest_sha256=hashlib.sha256(raw).hexdigest(),
                       scope="Known true prefixes. Recency uses the longest matching 1-4 token suffix, "
                             "then its latest earlier occurrence, ending at available history. Oracle may "
                             "choose any earlier occurrence with hindsight, overlap, and one free correct "
                             "token per entry pass. This bounds copy entry opportunities, not device time.",
                       panels=panels),f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","tokens","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--cap",type=int,default=8)
    p.add_argument("logs",type=Path,nargs="+")
    main(p.parse_args())
