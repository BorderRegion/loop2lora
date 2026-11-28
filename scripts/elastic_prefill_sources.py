"""Time the release of a correct response input within its own prompt's native loop sequence."""
import argparse
from collections import Counter
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest, records
from elastic_copy_frontier import copied
from elastic_insertion_clock import inputs
from elastic_matched_evidence import identifiers, independent_copy


BASE = Path("evidence/207")
SHALLOW = tuple(BASE/f"ouro-reference-service-{s}.jsonl" for s in ("smoke", "dev"))
TRAIN = BASE/"ouro-native-slo.jsonl"
MAX_INPUTS = 12


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as out:
        json.dump(data, out, separators=(",",":"), allow_nan=False)
        out.write("\n")


def before_eos(ids):
    return ids[:ids.index(0)] if 0 in ids else ids


def correct(ids, words):
    return next((i for i,(a,b) in enumerate(zip(ids,words)) if a!=b), min(len(ids),len(words)))


def majority(training, prefix, cap):
    history = tuple(prefix)
    result = []
    for _ in range(cap):
        counts = Counter(y[len(history)] for y in training if len(y)>len(history) and y[:len(history)]==history)
        if not counts:
            break
        word = min(counts, key=lambda w:(-counts[w],w))
        if word==0:
            break
        result.append(word)
        history += (word,)
    return result


def first_prompt_match(ids):
    """The default two-token search and earliest valid occurrence in Transformers 4.55.0."""
    for size in range(min(2,len(ids)-1),0,-1):
        for i in range(len(ids)-size):
            if ids[i:i+size]==ids[-size:]:
                return before_eos(ids[i+size:i+size+MAX_INPUTS])
    return []


def startup(reads, words, depth, policy):
    elapsed = 0
    earned = []
    for i, (word,values) in enumerate(zip(words, reads, strict=True)):
        if word==0:
            break
        choices = range(1,depth+1) if policy=="earliest_correct" else (1 if policy=="first" else depth//2,)
        delay = next((d for d in choices if values[d-1]==word), None)
        if delay is None or elapsed+delay>=depth:
            break
        elapsed += delay
        earned.append(dict(response_input=i, first_cycle=elapsed, native_visits_before_first_word=depth-elapsed))
    return earned


def prompt_readouts():
    by_row = {}
    for path in SHALLOW:
        saved=records(path)
        assert saved[0]["manifest_sha256"]==digest(MANIFEST)
        for item in saved:
            if item["kind"]!="request" or item.get("reference_mismatch"):
                continue
            rid=item["row"]
            events=item["events"]
            assert not item["cache"]["changed_tensors"] and all(
                e["reads"][-1]["proposal"]==e["actual"] for e in events)
            if rid in by_row:
                old=by_row[rid]["events"]
                assert events[:min(len(old),len(events))]==old[:min(len(old),len(events))]
                if len(old)>len(events):
                    continue
            by_row[rid]=item
    results={}
    for rid,item in sorted(by_row.items()):
        depth=item["depth"]
        words=[e["actual"] for e in item["events"]]
        reads=[[r["proposal"] for r in e["reads"]] for e in item["events"]]
        assert all(len(rr)==depth for rr in reads)
        choices={p:startup(reads,words,depth,p) for p in ("first","half","earliest_correct")}
        # A truncated record could leave room for unseen correct inputs.
        oracle=choices["earliest_correct"]
        left=oracle[-1]["native_visits_before_first_word"] if oracle else depth
        unseen=(list(range(left-1,0,-1)) if len(oracle)==len(words) and words[-1]!=0 else [])
        results[rid]=dict(depth=depth,mode=item["mode"],seed=item["seed"],prompt=item["input_tokens"],
                          words=words[:depth],reads=reads[:depth],earned=choices,
                          possible_unobserved_visits=unseen)
    return results


def main(output, token_cache, archived):
    spec=read(MANIFEST)
    meta={r["row"]:r for r in spec["requests"]}
    training=[]
    seen=set()
    for r in records(TRAIN):
        if r["kind"]=="request":
            rid=r["row"]
            assert rid not in seen and meta[rid]["quarter"]<2 and r["seed"]==meta[rid]["seed"]
            seen.add(rid)
            training.append(tuple(r["words"]))
    refs,_,_,_,_,_,_,_=inputs()
    held={r for r,m in meta.items() if m["quarter"]>=2}
    assert held.isdisjoint(seen) and len(held)==96
    if token_cache:
        tokens=identifiers(token_cache,held,spec)
    else:
        tokens=None
        compact=read(archived)["held"]
    prompts={}
    for rid in sorted(held):
        words=refs.get(rid,{}).get("words",[])
        lookup={}
        upstream={}
        for phase in ("arrival","after_first"):
            prefix=[] if phase=="arrival" else words[:1]
            if phase=="after_first" and not prefix:
                continue
            if tokens is not None:
                ids=tokens[rid]+prefix
                draft=copied(ids,MAX_INPUTS)
                assert draft==independent_copy(ids,MAX_INPUTS)
                draft=before_eos(draft)
                upstream[phase]=first_prompt_match(ids)
            else:
                draft=compact[str(rid)]["lookup"][phase]
                upstream[phase]=compact[str(rid)]["upstream"][phase]
            lookup[phase]=draft
        prompts[rid]=dict(quarter=meta[rid]["quarter"],depth=meta[rid]["ouro_depth"],mode=meta[rid]["mode"],
                          prompt_sha=meta[rid]["models"]["ouro"]["sha256"],known_words=words[:MAX_INPUTS+2],
                          complete=refs.get(rid,{}).get("complete",False),lookup=lookup,upstream=upstream,
                          majority_arrival=majority(training,(),MAX_INPUTS),
                          majority_after_first=majority(training,words[:1],MAX_INPUTS) if words else None)
    write(output, dict(source_sha256={str(p):digest(p) for p in (*SHALLOW,TRAIN,MANIFEST)},
                       token_cache_sha256=spec["token_cache_sha256"],training_rows=sorted(seen),
                       prompt_readouts=prompt_readouts(),held=prompts))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--token-cache",type=Path)
    cli.add_argument("--archived",type=Path,default=Path("evidence/231/sources.json"))
    a=cli.parse_args()
    main(a.output,a.token_cache,a.archived)
