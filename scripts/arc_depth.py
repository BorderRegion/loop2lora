"""Zero-shot ARC-Challenge answer likelihoods at six readouts of the same Huginn trajectory."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch

from huginn_runtime import initial, load_model, step


SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
DEPTHS = (4, 8, 12, 16, 24, 32)


def prepare(tokenizer, path):
    records = []
    enc = tokenizer.backend_tokenizer
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        prompt = "Question: " + r["question"] + "\nAnswer:"
        ctx = enc.encode(prompt, add_special_tokens=False).ids
        choices = r["choices"]["text"]
        options = [enc.encode(prompt+" "+c, add_special_tokens=False).ids for c in choices]
        if any(seq[:len(ctx)] != ctx or len(seq) <= len(ctx) for seq in options):
            raise ValueError("unstable continuation boundary: "+r["id"])
        records.append(dict(id=r["id"], i=i, start=len(ctx), choices=options, maxlen=max(map(len, options))-1,
                            lengths=list(map(len, choices)), gold=r["choices"]["label"].index(r["answerKey"])))
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate question id")
    return sorted(records, key=lambda r: (r["maxlen"], r["i"]))


def batches(records, cap):
    group = []
    options = 0
    for r in records:
        n = len(r["choices"])
        if group and r["maxlen"]*(options+n) > cap:
            yield group
            group, options = [], 0
        group.append(r)
        options += n
    if group:
        yield group


def materialize(model, group, device):
    t = max(r["maxlen"] for r in group)
    n = sum(len(r["choices"]) for r in group)
    # A regular right filler keeps MUSA on native causal SDPA. All scored positions precede it.
    ids = torch.zeros((n,t), dtype=torch.long)
    batch, positions, targets, lengths, states = [], [], [], [], []
    i = 0
    for r in group:
        # Sample a question-length initial state once. Choices share every prefix position.
        dummy = model.transformer.wte.weight.new_empty(1, r["maxlen"], model.config.n_embd)
        one = initial(model, dummy, 3211600+r["i"])
        padded = torch.nn.functional.pad(one, (0, 0, 0, t-r["maxlen"]))
        states.append(padded.expand(len(r["choices"]), -1, -1))
        for seq in r["choices"]:
            ids[i, :len(seq)-1] = torch.tensor(seq[:-1])
            count = len(seq)-r["start"]
            batch.extend([i]*count)
            positions.extend(range(r["start"]-1, len(seq)-1))
            targets.extend(seq[r["start"]:])
            lengths.append(count)
            i += 1
    gather = [torch.tensor(s, device=device) for s in (batch, positions, targets)]
    return ids.to(device), torch.cat(states), gather, lengths


def option_scores(logits, indices, lengths):
    b, t, labels = indices
    selected = logits[b,t].log_softmax(-1)
    values = selected.gather(-1, labels[:,None]).squeeze(-1).tolist()
    result, start = [], 0
    for n in lengths:
        result.append(sum(values[start:start+n]))
        start += n
    return result


@torch.inference_mode()
def main(args, model_tokenizer=None, depths=DEPTHS, model_tag=None):
    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != SHA256:
        raise ValueError("ARC-Challenge test fingerprint mismatch")
    model, tokenizer = model_tokenizer if model_tokenizer is not None else load_model(args.assets / "huginn", args.device)
    records = prepare(tokenizer, args.parquet)
    if len(records) != 1172:
        raise ValueError("unexpected dataset cardinality")
    already = set()
    resume = args.output.exists()
    if resume:
        rows = [json.loads(s) for s in args.output.read_text().splitlines()]
        if (rows[0]["sha256"] != SHA256 or rows[0]["cap"] != args.cap or rows[-1]["kind"] == "complete"
            or list(depths) != rows[0]["depths"] or rows[0].get("model_tag") != model_tag):
            raise ValueError("existing file has incompatible or complete measurements")
        already = {r["id"] for r in rows if r["kind"] == "question"}
    started = perf_counter()
    with args.output.open("a", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        if not resume:
            write(kind="setup", sha256=SHA256, cap=args.cap, depths=depths, model_tag=model_tag, seed_base=3211600,
                  bos=False, padding="right, ordinary token ID 0", samples=len(records), normalized="option character length",
                  data_revision="210d026faf9955653af8916fad021475a3f00453")
        check = not already
        count = len(already)
        for group in batches(records, args.cap):
            if all(r["id"] in already for r in group):
                continue
            ids, h0, indices, lengths = materialize(model, group, args.device)
            pos = torch.arange(ids.shape[-1], device=args.device)
            freq = model.freqs_cis.index_select(1, pos)
            e, _ = model.embed_inputs(ids, position_ids=pos)
            h, scores = h0, {}
            for t in range(1, max(depths)+1):
                h = step(model, h, e, freq, t)
                if t in depths:
                    logits = model.predict_from_latents(h, position_ids=pos).logits
                    scores[t] = option_scores(logits, indices, lengths)
                    if check:
                        official = model(input_ids=ids, input_states=h0, position_ids=pos, num_steps=t).logits
                        reference = option_scores(official, indices, lengths)
                        err = max(abs(a-b) for a, b in zip(scores[t], reference))
                        seq = group[0]["choices"][0]
                        ctx = group[0]["start"]
                        end = len(seq)-1
                        single = model(input_ids=ids[:1,:end], input_states=h0[:1,:end],
                                       position_ids=pos[:end], num_steps=t).logits
                        gold = torch.tensor(seq[ctx:], device=pos.device)
                        ref_single = single[0,ctx-1:end].log_softmax(-1).gather(-1, gold[:,None]).sum().item()
                        write(kind="native_check", depth=t, options=len(lengths), max_option_loglikelihood_error=err,
                              first_option_unpadded_difference=abs(ref_single-scores[t][0]))
                        if err > .001:
                            raise RuntimeError("native option score mismatch")
                        del official, single
                        check = False
                    del logits
            start = 0
            for r in group:
                n = len(r["choices"])
                if r["id"] not in already:
                    write(kind="question", id=r["id"], gold=r["gold"], char_lengths=r["lengths"],
                          scores={t: v[start:start+n] for t, v in scores.items()})
                    count += 1
                start += n
            if count//100 > (count-len(group))//100:
                print(f"scored {count}/{len(records)}", flush=True)
        write(kind="complete", questions=count, seconds_this_run=perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "parquet", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--cap", type=int, default=768, help="maximum padded option tokens per batch")
    p.add_argument("--device", default="musa")
    main(p.parse_args())
