"""Choose paired natural continuations using only the two frozen source texts."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import re

from transformers import AutoTokenizer

from layer_history import REV, digest
from prefill_dependencies import source_ids


INSTRUCTION = "\nContinue this quotation exactly as it occurs in the preceding passage.\nQuotation:"
SEED = 6045


def select(context, counts, other_counts, tokenizer, instruction, source, rng):
    pieces = {t: tokenizer.decode([t], clean_up_tokenization_spaces=False) for t in set(context)}
    frequency = Counter(context)
    groups = defaultdict(list)
    for pos in range(2048, len(context)-4096):
        quote = tuple(context[pos-12:pos])
        gold = context[pos]
        if counts[quote] != 1 or other_counts[quote] or not re.fullmatch(r" [A-Za-z]{3,18}", pieces[gold]):
            continue
        if not all(re.fullmatch(r" [A-Za-z]+", pieces[t]) for t in quote[-2:]):
            continue
        if not re.match(r"[\s.,!?:;\"')\]]", pieces[context[pos+1]]):
            continue
        text = tokenizer.decode(list(quote), clean_up_tokenization_spaces=False)
        if text.isascii() and text.isprintable() and re.match(r" [A-Za-z]", text):
            groups[quote[-2:]].append((pos, gold, quote, text))
    cues = sorted(groups)
    rng.shuffle(cues)
    chosen = []
    for cue in cues:
        pairs = list(combinations(groups[cue], 2))
        rng.shuffle(pairs)
        for a, b in pairs:
            if a[1] == b[1] or abs(a[0]-b[0]) < 2048:
                continue
            frequencies = frequency[a[1]], frequency[b[1]]
            if max(frequencies) > 3*min(frequencies):
                continue
            words = {w.lower() for w in re.findall(r"[a-zA-Z]+", a[3]+" "+b[3])}
            choices = [pieces[item[1]].strip().lower() for item in (a,b)]
            if len(set(choices)) != 2 or any(w in words for w in choices):
                continue
            pair = len(chosen)//2
            for member, (item, foil) in enumerate(((a,b),(b,a))):
                pos, gold, quote, text = item
                tail = instruction + list(quote)
                if tokenizer.decode(tail, clean_up_tokenization_spaces=False) != INSTRUCTION+text:
                    raise ValueError("query display differs from the literal input")
                chosen.append(dict(id=f"{source}-{pair}-{member}", source=source, pair=pair, member=member,
                                   position=pos, quote=text, quote_ids=quote, gold=gold, foil=foil[1],
                                   gold_text=pieces[gold], foil_text=pieces[foil[1]], tail_ids=tail))
            break
        if len(chosen) == 8:
            return chosen
    raise ValueError(f"could only form {len(chosen)//2} pairs in source {source}")


def main(args):
    ref = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if ref[0]["revision"] != REV or ref[-1]["kind"] != "complete":
        raise ValueError("incomplete source evidence")
    docs = {r["name"]:r for r in ref if r["kind"] == "document"}
    prefix = ref[0]["prefix"]
    tok = AutoTokenizer.from_pretrained(args.ouro, local_files_only=True)
    contexts, books = [], []
    for name, offset, ids in source_ids(args, tok):
        if digest(ids) != docs[name]["token_sha256"] or offset != docs[name]["char_offset"]:
            raise ValueError("changed source or tokenizer")
        contexts.append(ids[:prefix].tolist())
        books.append(dict(name=name, char_offset=offset, token_sha256=digest(ids),
                          prefix_sha256=digest(ids[:prefix]), capacity=len(ids)))
    counts = [Counter(tuple(c[p:p+12]) for p in range(len(c)-11)) for c in contexts]
    instruction = tok.backend_tokenizer.encode(INSTRUCTION, add_special_tokens=False).ids
    rng = random.Random(SEED)
    queries = []
    for i, context in enumerate(contexts):
        queries.extend(select(context, counts[i], counts[1-i], tok, instruction, i, rng))
    with args.output.open("x") as out:
        json.dump(dict(revision=REV, prefix=prefix, seed=SEED, books=books,
                       instruction=INSTRUCTION, queries=queries), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
