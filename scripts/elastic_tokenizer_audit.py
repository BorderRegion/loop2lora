"""Re-encode selected original messages with one serving backend's pinned tokenizer."""

import argparse
import json
from pathlib import Path

import tokenizers

from elastic_trace_prompts import SHAREGPT_SHA, TOKENIZER_SHA, conversations, file_sha, first_turn, token_sha, write_json


def main(args):
    versions = {"huginn": "0.22.2", "ouro": "0.21.4"}
    assert tokenizers.__version__ == versions[args.model]
    assert file_sha(args.source) == SHAREGPT_SHA and file_sha(args.tokenizer) == TOKENIZER_SHA[args.model]
    manifest = json.loads(args.manifest.read_text())
    selected = {r["source_index"]: r for r in manifest["requests"]}
    enc = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    checked = 0
    for index, item in enumerate(conversations(args.source)):
        if index in selected:
            row = selected[index]
            expected = row["models"][args.model]
            ids = enc.encode(first_turn(item), add_special_tokens=False).ids
            actual = ids[-row["input_limit"]:]
            if len(ids) != row["full_lengths"][args.model] or token_sha(actual) != expected["sha256"]:
                raise ValueError(f"token IDs differ for Azure row {row['row']}")
            checked += 1
    assert checked == len(selected)
    write_json(args.output, dict(model=args.model, version=tokenizers.__version__, checked=checked,
                                 tokenizer_sha256=file_sha(args.tokenizer), manifest_sha256=file_sha(args.manifest),
                                 source_sha256=SHAREGPT_SHA))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(TOKENIZER_SHA))
    for name in ("source", "tokenizer", "manifest", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
