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


def block_draft(history, remaining, cap, stops):
    """Reserve a target output after the copied inputs. A proposed EOS has no successor to verify."""
    if remaining < 1 or cap < 0:
        raise ValueError("no valid copy budget")
    if remaining == 1 or cap == 0:
        return []
    draft = copied(history, min(cap, remaining - 1))
    stop = next((i for i, token in enumerate(draft) if token in stops), len(draft))
    return draft[:stop]


def verify_blocks(prefix, words, limit, cap, stops):
    if not words or len(words) > limit or any(token in stops for token in words[:-1]):
        raise ValueError("invalid native continuation")
    if len(words) < limit and words[-1] not in stops:
        raise ValueError("incomplete native continuation")
    history = prefix + words[:1]
    committed = 1
    blocks = []
    while committed < limit and history[-1] not in stops:
        draft = block_draft(history, limit - committed, cap, stops)
        start = committed
        for index in range(len(draft) + 1):
            target = words[committed]
            history.append(target)
            committed += 1
            if index == len(draft) or draft[index] != target:
                break
        blocks.append([len(draft) + 1, committed - start])
    if committed != len(words):
        raise ValueError("copy verification did not reach the native stop")
    return blocks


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
    if args.cap < 0:
        raise ValueError("negative copy horizon")
    raw=args.manifest.read_bytes()
    manifest=json.loads(raw)
    inputs=args.tokens.read_bytes()
    if hashlib.sha256(inputs).hexdigest()!=manifest["token_cache_sha256"]:
        raise ValueError("copy analysis requires recorded native prompt IDs")
    ids=json.loads(inputs)
    budgets={r["row"]:r["output_budget"] for r in manifest["requests"]}
    metadata={}
    if args.native_eos_log:
        eos_raw=args.native_eos_log.read_bytes()
        native=[json.loads(line) for line in eos_raw.splitlines()]
        if (native[0].get("model")!="ouro" or native[-1]["kind"]!="complete"
                or native[0]["manifest_sha256"]!=hashlib.sha256(raw).hexdigest()):
            raise ValueError("invalid Ouro generation configuration source")
        configurations={tuple(sorted(r["eos"])) if isinstance(r["eos"],list) else (r["eos"],)
                        for r in native if "eos" in r}
        if len(configurations)!=1:
            raise ValueError("native runs disagree on EOS")
        stops=set(configurations.pop())
        if not stops or any(not isinstance(t,int) for t in stops):
            raise ValueError("missing native EOS identifiers")
        metadata=dict(eos=sorted(stops),eos_source=args.native_eos_log.name,
                      eos_source_sha256=hashlib.sha256(eos_raw).hexdigest(),
                      full_depth_copy_scope="Each [positions, commits] pair advances a single actual "
                      "request. The draft sees only committed history, its original output limit and EOS. "
                      "The target supplies the first mismatch or the bonus after a matched draft. "
                      "All input positions pay every target visit. No shallow filtering or timing.")
    panels=[]
    for path in args.logs:
        payload=path.read_bytes()
        raw_log=gzip.decompress(payload) if path.suffix==".gz" else payload
        records=[json.loads(s) for s in raw_log.splitlines()]
        if (records[-1]["kind"]!="complete" or records[0].get("model","ouro")!="ouro"
                or records[0]["manifest_sha256"]!=hashlib.sha256(raw).hexdigest()):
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
        clients=[]
        for rid,words in series.items():
            prefix=ids[str(rid)]["ouro"]
            client=dict(row=rid,**trajectory(prefix,words,args.cap))
            if metadata:
                limit=min(budgets[rid],records[0].get("limit",budgets[rid]))
                client["full_depth_copy_blocks"]=verify_blocks(prefix,words,limit,args.cap,stops)
            clients.append(client)
        panel=dict(file=path.name,sha256=hashlib.sha256(payload).hexdigest(),requests=len(clients),
                           final_positions=sum(c["outputs_after_first"] for c in clients),
                           recency_matched_lengths=dict(Counter(n for c in clients for n in c["copy_matches"])),
                           oracle_min_entry_passes=sum(c["oracle_min_entry_passes"] for c in clients),clients=clients)
        if metadata:
            blocks=[block for c in clients for block in c["full_depth_copy_blocks"]]
            positions=sum(w for w,_ in blocks)
            commits=sum(n for _,n in blocks)
            if commits!=panel["final_positions"] or len(blocks)<panel["oracle_min_entry_passes"]:
                raise ValueError("entry lower bound or complete-request accounting failed")
            panel["full_depth_copy"]=dict(blocks=len(blocks),positions=positions,commits=commits,
                                           discarded=positions-commits,
                                           widths=dict(sorted(Counter(w for w,_ in blocks).items())))
        panels.append(panel)
    with args.output.open("x") as f:
        json.dump(dict(model="ouro",copy_cap=args.cap,manifest_sha256=hashlib.sha256(raw).hexdigest(),
                       scope="Known true prefixes. Recency uses the longest matching 1-4 token suffix, "
                             "then its latest earlier occurrence, ending at available history. Oracle may "
                             "choose any earlier occurrence with hindsight, overlap, and one free correct "
                             "token per entry pass. This bounds copy entry opportunities, not device time.",
                       **metadata,panels=panels),f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","tokens","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--cap",type=int,default=8)
    p.add_argument("--native-eos-log",type=Path,help="Include full-depth copy replay using this official Ouro run's EOS.")
    p.add_argument("logs",type=Path,nargs="+")
    main(p.parse_args())
