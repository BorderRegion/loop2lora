"""Test whether changing only two distant answers changes the model's retrieval."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from cache_layout import PaddedFull
from coalesced_refresh import Execution
from layer_history import REV, digest
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt
from real_row_refresh import native_build
from recurrent_prefill import SharedPromptReader


PREFIX, CAPACITY = 32704, 32768
LOCATIONS = (4096, 12288, 20480, 26624)
VOCAB = ((("Aster", "Birch"), ("Willow", "Cedar"), (" red", " blue")),
         (("Maple", "Elm"), ("Raven", "Finch"), (" green", " gold")))
INSTRUCTION = "\nUsing the ledger entries above, complete the answer with just the code word.\n"


def prepare(args, tok):
    def encode(s):
        return tok.backend_tokenizer.encode(s, add_special_tokens=False).ids

    instruction = encode(INSTRUCTION)
    books, histories = [], []
    for i, (name, offset, raw) in enumerate(source_ids(args, tok)):
        lockers, parcels, colors = VOCAB[i]
        encoded = [encode(c) for c in colors]
        if any(len(c) != 1 for c in encoded) or encoded[0] == encoded[1]:
            raise ValueError("answers must be distinct single tokens")
        labels = [x[0] for x in encoded]
        questions = []
        variants, records = [], []
        for swap in (0, 1):
            material = raw[:PREFIX].clone()
            strings = (f"\nLedger entry. The code word for locker {lockers[0]} is{colors[swap]}.\n",
                       f"\nLedger entry. The parcel named {parcels[1]} is kept in locker {lockers[1]}.\n",
                       f"\nLedger entry. The code word for locker {lockers[1]} is{colors[1-swap]}.\n",
                       f"\nLedger entry. The parcel named {parcels[0]} is kept in locker {lockers[0]}.\n")
            parts = []
            for start, literal in zip(LOCATIONS, strings, strict=True):
                ids = encode(literal)
                material[start:start+len(ids)] = torch.tensor(ids)
                parts.append(dict(start=start, text=literal, ids=ids))
            records.append(parts)
            variants.append(material)
        differences = (variants[0] != variants[1]).nonzero().flatten().tolist()
        if len(differences) != 2 or any(variants[s][differences].tolist()!=labels[s:]+labels[:s] for s in (0, 1)):
            raise ValueError("counterfactual edits must swap exactly two words")
        for kind in ("direct", "linked"):
            for j in range(2):
                literal = (f"The code word for locker {lockers[j]} is" if kind == "direct" else
                           f"The code word for the locker holding the parcel named {parcels[j]} is")
                full = encode(INSTRUCTION+literal)
                if full[:len(instruction)] != instruction or PREFIX+len(full)>CAPACITY:
                    raise ValueError("question tokenization or capacity differs")
                questions.append(dict(id=kind+str(j), kind=kind, key=j, text=literal, tail=full[len(instruction):]))
        books.append(dict(name=name, char_offset=offset, token_sha256=digest(raw),
                          variants=[digest(x) for x in variants], records=records, changed_positions=differences,
                          colors=colors, labels=labels, questions=questions))
        histories.append(variants)
    manifest = dict(revision=REV, seed=85001, prefix=PREFIX, capacity=CAPACITY, books=books,
                    instruction=INSTRUCTION, instruction_ids=instruction)
    return manifest, histories


def answers(model, source, bank, read_mode, context, instruction, questions, replay):
    ids = context.to(bank.buffers[0][0].device)
    last_prompt(model, source, bank, ids)
    reader = PaddedFull() if read_mode=="dense" else SharedPromptReader(bank, model, ids.device)

    def advance(tokens, pos):
        pred = None
        for j, token in enumerate(tokens, pos):
            bank.pos = j
            reader.begin(j)
            at = torch.tensor([j], device=ids.device)
            x = torch.tensor([[token]], device=ids.device)
            pred = decode(model, bank, x, at, 4)
            if reader.count != 96:
                raise ValueError("incomplete question read")
        return pred.float().log_softmax(-1).cpu()

    with patch.object(source, "eager_attention_forward", reader):
        advance(instruction, bank.prefix)
        start = bank.prefix+len(instruction)
        outputs = {q["id"]:advance(q["tail"], start) for q in questions}
        error = None
        if replay:
            q = questions[0]
            last = advance(q["tail"], start)
            error = float((last-outputs[q["id"]]).abs().max())
            if error>1e-4:
                raise ValueError("different question tail affected a replay")
    return outputs, error


def score(outputs, reference, dense, book, swap, tok):
    rows = {}
    for q in book["questions"]:
        qid = q["id"]
        gold = book["labels"][swap ^ q["key"]]
        foil = book["labels"][1 ^ swap ^ q["key"]]
        lp = outputs[qid]
        top = int(lp.argmax())
        def kl(target):
            p = target[qid]
            return float((p.exp()*(p-lp)).sum())
        rows[qid] = dict(gold=gold, foil=foil, gold_logp=float(lp[gold]), foil_logp=float(lp[foil]),
                         margin=float(lp[gold]-lp[foil]), top=top, top_text=tok.decode([top]),
                         rank=1+int((lp>lp[gold]).sum()), kl_vs_wide=None if reference is None else kl(reference),
                         kl_vs_dense=kl(dense))
    return rows


def paired_conditions(records):
    if len(records)!=2 or records[0].keys()!=records[1].keys():
        raise ValueError("incomplete or unequal paired questions")
    paired = {}
    for q in records[0]:
        a, b = records[0][q], records[1][q]
        if (a["gold"], a["foil"])!=(b["foil"], b["gold"]):
            raise ValueError("paired answers did not reverse")
        paired[q] = dict(reverses=min(a["margin"],b["margin"])>0,
                         mean_margin=(a["margin"]+b["margin"])/2,
                         free_correct=int(a["top"]==a["gold"])+int(b["top"]==b["gold"]))
    return paired


def direct_pass(paired):
    qs = [v for k,v in paired.items() if k.startswith("direct")]
    return len(qs)==2 and all(v["reverses"] for v in qs) and mean(v["mean_margin"] for v in qs)>=1


def retained(paired, wide, keys):
    return (all(paired[q]["reverses"] for q in keys)
            and sum(paired[q]["mean_margin"] for q in keys)>=.8*sum(wide[q]["mean_margin"] for q in keys))


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    if json.loads(args.panel.read_text())["seed"]!=85001 or json.loads(args.model_manifest.read_text())["revision"]!=REV:
        raise ValueError("incorrect panel or checkpoint")
    tok = AutoTokenizer.from_pretrained(args.ouro, local_files_only=True)
    manifest, contexts = prepare(args, tok)
    if args.prepare:
        with args.questions.open("x") as out:
            out.write(json.dumps(manifest, indent=2)+"\n")
        return
    if json.loads(args.questions.read_text())!=json.loads(json.dumps(manifest)) or not args.output:
        raise ValueError("changed CPU task or missing output")
    model, _, source = load_ouro(args.ouro, args.device)
    engine = Execution(args.device, None)
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        emit(kind="setup", revision=REV, torch=str(torch.__version__), device=torch.musa.get_device_name(),
             prefix=PREFIX, questions_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest())
        for i, book in enumerate(manifest["books"]):
            tick = perf_counter()
            targets, arms = {}, {}
            emit(kind="document", i=i, name=book["name"], variants=book["variants"])

            def run(arm, modes):
                results = {m:[] for m in modes}
                for s, context in enumerate(contexts[i]):
                    ids = context.to(args.device)
                    if arm == "fixed":
                        bank, _ = engine(model, source, ids, CAPACITY, "fixed")
                    else:
                        bank, _ = native_build(model, source, ids, CAPACITY, arm)
                    for m in modes:
                        key = "dense" if m=="dense" else arm
                        outputs, error = answers(model, source, bank, m, ids, manifest["instruction_ids"],
                                                 book["questions"], i==0 and s==0 and arm=="native")
                        if arm=="native":
                            targets[s,m] = outputs
                        rows = score(outputs, targets.get((s,"wide")), targets[s,"dense"], book, s, tok)
                        results[m].append(rows)
                        emit(kind="answer", i=i, swap=s, arm=key, responses=rows, replay_error=error,
                             refresh_blocks=engine.last["block_ids"] if arm=="fixed" else None)
                    del bank
                    torch.musa.empty_cache()
                for m, rows in results.items():
                    key = "dense" if m=="dense" else arm
                    arms[key] = paired_conditions(rows)
                    emit(kind="paired", i=i, arm=key, queries=arms[key])
                    print(book["name"], key, [(q, v["reverses"],round(v["mean_margin"],2)) for q,v in arms[key].items()],
                          flush=True)

            run("native", ("dense","wide"))
            elapsed = perf_counter()-tick
            reason = None
            keys = [q for q in arms["dense"] if arms["dense"][q]["reverses"] and arms["native"][q]["reverses"]]
            if not direct_pass(arms["dense"]):
                reason = "dense reference cannot recover both direct swaps"
            elif not direct_pass(arms["native"]):
                reason = "wide reader cannot recover both direct swaps"
            elif elapsed>90:
                reason = "reference time"
            emit(kind="gate", i=i, seconds=elapsed, keys=keys, reason=reason)
            if reason is None:
                for arm in ("three","two","fixed"):
                    if perf_counter()-tick>165:
                        reason = "book time"
                        break
                    run(arm, ("wide",))
                if reason is None and all(retained(arms[a], arms["native"], keys) for a in ("two","fixed")):
                    reason = "two and fixed retain all reference-sensitive pairs and margin"
            elapsed = perf_counter()-tick
            if reason is None and elapsed>165:
                reason = "book time"
            emit(kind="document_complete", i=i, seconds=elapsed, reason=reason)
            if reason is not None:
                break
        emit(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ouro","texts","panel","model_manifest","questions"):
        p.add_argument(key, type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--device", default="musa")
    p.add_argument("--prepare", action="store_true")
    main(p.parse_args())
