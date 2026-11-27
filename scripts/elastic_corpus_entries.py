"""Measure causal one- and two-token successor tables on a disjoint ShareGPT development split."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import tokenizers

from elastic_entry_sources import load
from elastic_trace_prompts import SHAREGPT_SHA, TOKENIZER_SHA, conversations, file_sha, first_turn, label_hash


def query_keys(refs, tokens):
    result = {}
    for rid,ref in refs.items():
        words = ref["words"]
        before = [tokens[str(rid)]["ouro"][-1], *words[:-2]]
        result[rid] = list(zip(before, words[:-1], strict=True))
    return result


def build(corpus, encoder, manifest, queries):
    seen_ids = {r["conversation_hash"] for r in manifest["requests"]}
    seen_text = {r["text_sha256"] for r in manifest["requests"]}
    singles = {key for pairs in queries.values() for _,key in pairs}
    doubles = {pair for pairs in queries.values() for pair in pairs}
    table = defaultdict(Counter)
    tally, fingerprint = Counter(), sha256()
    for item in conversations(corpus):
        tally["source_scanned"] += 1
        human = first_turn(item)
        turns = item.get("conversations", [])
        if not human or len(turns)<2 or turns[1].get("from") != "gpt":
            continue
        reply = (turns[1].get("value") or "").strip()
        uid = label_hash("conversation", item["id"])
        if not reply or int(uid[0],16) >= 8:
            continue
        h,a = [sha256(s.encode()).hexdigest() for s in (human,reply)]
        if uid in seen_ids or h==a or h in seen_text or a in seen_text:
            tally["duplicate_or_eval"] += 1
            continue
        encoded = [encoder.encode(s,add_special_tokens=False).ids for s in (human,reply)]
        if not all(encoded):
            continue
        seen_ids.add(uid)
        seen_text.update((h,a))
        fingerprint.update(bytes.fromhex(uid+h+a))
        for full in encoded:
            ids = full[:2048]
            tally["used_tokens"] += len(ids)
            tally["truncated_turns"] += int(len(full)>len(ids))
            for i,(key,word) in enumerate(zip(ids, ids[1:])):
                if key in singles:
                    table[(key,)][word] += 1
                if i and (ids[i-1],key) in doubles:
                    table[(ids[i-1],key)][word] += 1
        tally["conversations"] += 1
        if tally["conversations"]==4096:
            break
    if tally["conversations"]!=4096:
        raise ValueError("development split exhausted before reaching frozen size")
    return table, dict(tally), fingerprint.hexdigest()


def main(args):
    if file_sha(args.corpus)!=SHAREGPT_SHA or file_sha(args.tokenizer)!=TOKENIZER_SHA["ouro"]:
        raise ValueError("unexpected corpus or tokenizer")
    refs,tokens,manifest = load()
    queries = query_keys(refs,tokens)
    start = perf_counter_ns()
    enc = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    table,counts,fingerprint = build(args.corpus,enc,manifest,queries)
    tops = {k:sorted(c.items(), key=lambda p:(-p[1],p[0]))[:32] for k,c in table.items()}
    best = {k:entries[0][0] for k,entries in tops.items()}
    build_ns = perf_counter_ns()-start
    events = {}
    for rid,pairs in queries.items():
        row = []
        for pair,word in zip(pairs,refs[rid]["words"][1:],strict=True):
            entry = {}
            for name,k in (("one",(pair[1],)),("two",pair)):
                frequency = table[k][word] if k in table else 0
                entry[name] = dict(pick=best.get(k), count=frequency,
                                   rank_if_seen=(1+sum(v>frequency for v in table[k].values()) if frequency else None),
                                   unique=len(table[k]) if k in table else 0)
            row.append(entry)
        events[rid] = row

    def lookup(pair):
        return best.get(pair, best.get((pair[1],)))
    inputs = [pair for pairs in queries.values() for pair in pairs]
    expected = [lookup(p) for p in inputs]
    times = []
    for _ in range(31):
        start = perf_counter_ns()
        choices = [lookup(p) for p in inputs]
        times.append(perf_counter_ns()-start)
        assert choices == expected
    result = dict(corpus_sha256=SHAREGPT_SHA,tokenizer_sha256=TOKENIZER_SHA["ouro"],
                  tokenizers_version=tokenizers.__version__,development_ids_and_messages_sha256=fingerprint,
                  counts=counts,events=events,top32=[(key,vals) for key,vals in sorted(tops.items())],
                  output_order="frequency descending, token ID ascending; oracle includes ties",
                  used_query_keys_only=True,turn_limit=2048,table_build_ns=build_ns,
                  two_then_one_lookup=dict(queries_per_repeat=len(inputs),total_ns=times))
    with args.output.open("x") as f:
        f.write(json.dumps(result,separators=(",",":"))+"\n")
    print(counts, "key count",len(tops),"build seconds",round(build_ns/1e9,3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","tokenizer","output"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
