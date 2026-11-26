"""Score the same blinded two-choice queries under each long context."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def summaries(answers, queries):
    result = {}
    observations = {(r["arm"],r["context"],r["query"]): r for r in answers}
    if len(observations) != len(answers):
        raise ValueError("duplicate lookup result")
    for arm in sorted({r["arm"] for r in answers}):
        books = {}
        for source in (0,1):
            questions = [q for q in queries if q["source"] == source]
            if len(questions) != 8:
                raise ValueError("unexpected question count")
            sides = {}
            for name, context in (("matched",source), ("swapped",1-source)):
                rows = [observations.get((arm,context,q["id"])) for q in questions]
                if not any(rows):
                    continue
                if not all(rows):
                    raise ValueError("partial queries within one context")
                pairs, margins = {}, []
                for q,r in zip(questions,rows):
                    if (q["gold"],q["foil"]) != (r["gold"],r["foil"]):
                        raise ValueError("changed gold or foil")
                    margin = r["gold_logp"]-r["foil_logp"]
                    margins.append(margin)
                    pairs.setdefault(q["pair"],[]).append(margin>0)
                if len(pairs)!=4 or any(len(pair)!=2 for pair in pairs.values()):
                    raise ValueError("incomplete quotation pairs")
                sides[name] = dict(binary=sum(m>0 for m in margins), ties=margins.count(0),
                                   complete_pairs=sum(all(pair) for pair in pairs.values()),
                                   free_top=sum(r["free_id"]==r["gold"] for r in rows),
                                   mean_margin=mean(margins),mean_gold_nll=-mean(r["gold_logp"] for r in rows))
            if len(sides)==2:
                delta = sides["matched"]["mean_margin"]-sides["swapped"]["mean_margin"]
                sides["context_gain"] = delta
                sides["native_gate"] = (sides["matched"]["binary"]>=6 and
                                        sides["matched"]["complete_pairs"]>=2 and delta>=.5)
            books[source] = sides
        result[arm] = books
    return result


def report(path, manifest):
    raw = [json.loads(s) for s in path.read_text().splitlines()]
    if (raw[0]["kind"]!="setup" or raw[-1]["kind"]!="complete" or
            raw[0]["manifest_sha256"]!=hashlib.sha256(manifest.read_bytes()).hexdigest()):
        raise ValueError("capture or manifest mismatch")
    answers = [r for r in raw if r["kind"]=="answer"]
    queries = json.loads(manifest.read_text())["queries"]
    results = summaries(answers, queries)
    gate = next(r for r in raw if r["kind"]=="native_gate")
    if all(b["native_gate"] for b in results["full4"].values())!=gate["quality"]:
        raise ValueError("online and offline decision disagree")
    for arm in ("shared4096","per_loop4096"):
        for i,book in results.get(arm,{}).items():
            if "context_gain" in book:
                native = results["full4"][i]["matched"]["complete_pairs"]
                book["preserved"] = book["matched"]["complete_pairs"]>=native-1 and book["context_gain"]>=.5
    return dict(seconds=raw[-1]["seconds"],native_gate=gate,results=results,
                checks=[r for r in raw if r["kind"]=="check"],
                panels=[r for r in raw if r["kind"]=="panel"],
                recovery=[r for r in raw if r["kind"]=="recovery"],
                resource_gates=[r for r in raw if r["kind"]=="resource_gate"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("manifest",type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.path,args.manifest),indent=2))
