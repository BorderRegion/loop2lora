"""Independent inference panel with delayed native histories and regular block self-speculation."""

import argparse
import json
from pathlib import Path

from early_wake import Decoder, main
from huginn_runtime import article_panel


ARMS = ["raw", "serial", "early_dynamic", "late", "draft2", "latest", "late_latest",
        "draft4", "lead", "late_latest_repeat", "latest_repeat", "late_repeat"]
QUESTIONS = [
    "A library receives five boxes with 14 books in each box. After putting 18 books on display, the librarian divides the rest equally between four shelves. How many books go on each shelf? Show your reasoning.\nAnswer:",
    "At a school concert, 32 tickets were sold at 6 dollars each and 18 tickets were sold at 4 dollars each. The hall costs 90 dollars to rent. What money remains after paying for the hall? Work it out.\nAnswer:",
]


def independent_panel(args, tokenizer):
    exclude = set()
    for path in [args.exclusions, Path("evidence/145/panel.jsonl")]:
        with path.open() as rows:
            for line in rows:
                r = json.loads(line)
                if r.get("kind") == "document" and r["corpus"] == "wiki_test":
                    exclude.add(r["meta"]["article"])
                elif r.get("kind") == "prompt" and r["domain"] == "wiki":
                    exclude.add(r["article"])
    panel = [(dict(domain="wiki", **meta), ids[:-1].tolist()) for meta, ids in
             article_panel(args.assets / "test.parquet", tokenizer, 96, 2, 146019, exclude)]
    for question in QUESTIONS:
        ids = tokenizer.backend_tokenizer.encode(question, add_special_tokens=False).ids
        panel.append((dict(domain="arithmetic", prompt=question), ids))
    return panel


class VerifiedDecoder(Decoder):
    def __init__(self, model, cache, shallow, states, prefix, depth, stride, arm):
        self.draft_size = int(arm[5:]) if arm.startswith("draft") else 0
        mode = "early_dynamic" if self.draft_size else arm.removesuffix("_repeat")
        super().__init__(model, cache, shallow, states, prefix, depth, stride, mode)

    def generate(self, first, count, eos):
        if not self.draft_size:
            return super().generate(first, count, eos)
        words, events, word = [], [], first
        while len(words) < count:
            start = self.prefix + len(words)
            max_inputs = min(self.draft_size + 1, count - len(words))
            tokens, guesses = [], []
            bonus_shallow = None
            for offset in range(max_inputs):
                token = self.token(start + offset, word)
                for depth in range(1, self.stride + 1):
                    token.state, = self.pack([(True, token.pos, depth)], [token.state], 0, [token.embed])
                tokens.append(token)
                if offset + 1 == max_inputs:
                    # This input can give the extra verified word. Its shallow Coda KV is needed for future drafts.
                    bonus_shallow = token.state
                    break
                word, = self.pack([(False, token.pos, self.stride)], [token.state], 0)
                guesses.append(word)
                if word == eos:
                    break
            for depth in range(self.stride + 1, self.depth + 1):
                rows = [(True, token.pos, depth) for token in tokens]
                hidden = self.pack(rows, [token.state for token in tokens], 0, [token.embed for token in tokens])
                for token, h in zip(tokens, hidden):
                    token.state = h
            rows = [(True, token.pos, self.depth) for token in tokens]
            hidden = [token.state for token in tokens]
            if bonus_shallow is not None:
                rows.append((False, tokens[-1].pos, self.stride))
                hidden.append(bonus_shallow)
            verified = self.pack(rows, hidden, 0)[:len(tokens)]
            for j, word in enumerate(verified):
                words.append(word)
                if word == eos or (j < len(guesses) and word != guesses[j]):
                    break
            committed = len(words) - (start - self.prefix)
            self.bank.truncate(start + committed - 1)
            events.append(dict(start=start, guesses=guesses, target=verified, accepted_output=committed,
                               core_calls=len(tokens) * self.stride + self.depth - self.stride))
            if word == eos:
                break
        return words, events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="musa")
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--docs", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--exclusions", type=Path, default=Path("evidence/114/margins.jsonl"))
    main(parser.parse_args(), independent_panel, VerifiedDecoder, ARMS, 146200)
