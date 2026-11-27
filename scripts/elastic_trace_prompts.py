"""Match frozen Azure arrivals to disjoint ShareGPT conversations, retaining token IDs locally."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import tokenizers


SHAREGPT_SHA = "183c744455c6be491dba42ffee41afdae06d1d79adbcd86b7fef30d2a3206f86"
TOKENIZER_SHA = {
    "huginn": "9cc201a5061b70aba0d227ef9766fcfe21e0989e0c0ba442b4d7732c4de12308",
    "ouro": "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d",
}


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def label_hash(label, value):
    return hashlib.sha256(f"E207/{label}/{value}".encode()).hexdigest()


def token_sha(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def conversations(path):
    """Decode the checked outer JSON array without loading the whole corpus into memory."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        chunk = 1 << 18
        buffer = stream.read(chunk).lstrip()
        if not buffer.startswith("["):
            raise ValueError("expected an outer JSON array")
        cursor = 1
        while True:
            while cursor < len(buffer) and buffer[cursor] in " \r\n\t,":
                cursor += 1
            if cursor < len(buffer) and buffer[cursor] == "]":
                return
            try:
                obj, end = decoder.raw_decode(buffer, cursor)
            except json.JSONDecodeError:
                extra = stream.read(chunk)
                if not extra:
                    raise ValueError("truncated conversation array") from None
                buffer = buffer[cursor:] + extra
                cursor = 0
            else:
                yield obj
                cursor = end


def first_turn(item):
    turns = item.get("conversations") or []
    if not item.get("id") or not turns or turns[0].get("from") != "human":
        return ""
    return (turns[0].get("value") or "").strip()


def candidates(source, encoders):
    pools = {"development": [], "holdout": []}
    seen_ids, seen_text = set(), set()
    count = 0
    for index, item in enumerate(conversations(source)):
        count += 1
        message = first_turn(item)
        if not message:
            continue
        uid = label_hash("conversation", item["id"])
        content = hashlib.sha256(message.encode()).hexdigest()
        if uid in seen_ids or content in seen_text:
            continue
        seen_ids.add(uid)
        seen_text.add(content)
        lengths = tuple(len(enc.encode(message, add_special_tokens=False)) for enc in encoders.values())
        if min(lengths) == 0:
            continue
        split = "development" if int(uid[0], 16) < 8 else "holdout"
        pools[split].append((index, uid, content, lengths))
    return pools, count


def assignments(windows, pools):
    result = {}
    for split, pool in pools.items():
        requests = []
        for window in windows:
            if window["split"] != split:
                continue
            rows = window["requests"]
            half = len(rows) // 2
            halves = {key: {r["row"] for r in sorted(rows, key=lambda r: label_hash(key, r["row"]))[:half]}
                      for key in ("deep", "tight", "sampling")}
            for row in rows:
                key = row["row"]
                requests.append(dict(**row, quarter=window["quarter"], split=split,
                                     huginn_depth=32 if key in halves["deep"] else 16,
                                     ouro_depth=8 if key in halves["deep"] else 4,
                                     slo="tight" if key in halves["tight"] else "relaxed",
                                     mode="sampling" if key in halves["sampling"] else "greedy",
                                     seed=int(label_hash("seed", key)[:8], 16)))
        for row in sorted(requests, key=lambda r: (-r["input_tokens"], r["row"])):
            limit = 4096 - row["output_budget"]
            if limit < 1:
                raise ValueError("output budget exceeds shared position capacity")
            target = min(row["input_tokens"], limit)
            def distance(candidate):
                diffs = [abs(n - target) for n in candidate[3]]
                return max(diffs), sum(diffs), candidate[1]
            best = min(range(len(pool)), key=lambda i: distance(pool[i]))
            index, uid, content, lengths = pool.pop(best)
            result[index] = dict(**row, source_index=index, conversation_hash=uid, text_sha256=content,
                                 target_input=target, input_limit=limit,
                                 full_lengths=dict(zip(TOKENIZER_SHA, lengths)))
    return result


def write_json(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def main(args):
    manifest = json.loads(args.arrivals.read_text())
    if file_sha(args.source) != SHAREGPT_SHA or any(
            file_sha(getattr(args, m)) != expected for m, expected in TOKENIZER_SHA.items()):
        raise ValueError("corpus or tokenizer revision mismatch")
    if args.output.exists() or args.tokens.exists():
        raise FileExistsError("use new evidence and token-cache paths")
    encoders = {m: tokenizers.Tokenizer.from_file(str(getattr(args, m))) for m in TOKENIZER_SHA}
    pools, count = candidates(args.source, encoders)
    available = {s: len(p) for s, p in pools.items()}
    selected = assignments(manifest["azure"]["windows"], pools)
    cache = {}
    for index, item in enumerate(conversations(args.source)):
        if index not in selected:
            continue
        row, text = selected[index], first_turn(item)
        assert row["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        row["models"] = {}
        cache[row["row"]] = {}
        for model, enc in encoders.items():
            ids = enc.encode(text, add_special_tokens=False).ids
            assert len(ids) == row["full_lengths"][model]
            used = ids[-row["input_limit"]:]
            row["models"][model] = dict(tokens=len(used), left_trim=len(ids)-len(used),
                                        delta_from_target=len(used)-row["target_input"], sha256=token_sha(used))
            cache[row["row"]][model] = used
    rows = sorted(selected.values(), key=lambda r: r["row"])
    if len(rows) != sum(len(w["requests"]) for w in manifest["azure"]["windows"]) or len(cache) != len(rows):
        raise ValueError("incomplete one-to-one assignment")
    for model in TOKENIZER_SHA:
        if len({r["models"][model]["sha256"] for r in rows}) != len(rows):
            raise ValueError("post-tokenization duplicate")
    write_json(args.tokens, cache)
    write_json(args.output, dict(corpus_sha256=SHAREGPT_SHA, corpus_revision="192ab2185289094fc556ec8ce5ce1e8e587154ca",
                                 arrival_manifest_sha256=file_sha(args.arrivals), tokenizer_sha256=TOKENIZER_SHA,
                                 tokenizers_version=tokenizers.__version__, source_conversations=count,
                                 unique_eligible_by_split=available, ids_sha_encoding="uint32 little endian",
                                 common_position_limit=4096, token_cache_sha256=file_sha(args.tokens), requests=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "arrivals", "huginn", "ouro", "tokens", "output"):
        parser.add_argument(field, type=Path)
    main(parser.parse_args())
