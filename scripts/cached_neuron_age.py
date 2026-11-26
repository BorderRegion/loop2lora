"""Run ten partial FFN iterations with each neuron's last actually observed gates."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

import torch

from candidate_margins import FourBit, fingerprint, readout
from candidate_margins_report import read
from causal_control import REV
from ffn_jump import ANCHORS
from huginn_runtime import article_panel, initial, load_model, step, sync
from observable_neurons import row_moments, sensitivity, square_norm


MODES = ("level", "tangent", "age", "distance", "true_delta")
DEPTHS = (11, 12, 14, 15, 16)


def documents(args, tok, reference, books):
    used = {r["meta"]["article"] for r in reference if r["kind"] == "document" and r["corpus"] == "wiki_test"}
    articles = article_panel(args.assets / "test.parquet", tok, 128, 8, 120021, used)
    if len(used) != 16 or any(meta["article"] in used for meta, _ in articles):
        raise ValueError("old article in new panel")
    old_books = {int(r["meta"]["id"]) for r in reference if r["kind"] == "document" and r["corpus"] == "pg19"}
    for i, ((meta, ids), book) in enumerate(zip(articles, books["books"], strict=True)):
        yield "wiki_test", i, meta, ids
        path = args.texts / Path(book["name"]).name
        if fingerprint(path) != book["sha256"] or int(path.stem) in old_books:
            raise ValueError("incorrect book identity")
        tokens = tok.backend_tokenizer.encode(path.read_text(), add_special_tokens=False).ids
        start = random.Random(120041 + int(path.stem)).randrange(len(tokens) - 128)
        yield "pg19", i, {"name": book["name"], "generation": book["generation"], "offset": start}, torch.tensor(tokens[start:start+129])


class Refresh:
    def __init__(self, layers, moments, down, mode):
        self.layers = layers
        self.moments = moments
        self.down = down
        self.mode = mode
        self.keep = layers[0].proj.weight.shape[1] // 4
        self.cache = {}
        self.visits = []

    def install(self, stack):
        for i, layer in enumerate(self.layers):
            stack.enter_context(patch.object(layer, "forward", partial(self.forward, i)))

    def select(self, i, x, gate, up, activation, stamp, history):
        if self.mode == "level":
            power = activation.float().square()
        else:
            power = square_norm(*sensitivity(gate.float(), up.float()), self.moments[i]).clamp_min(0.)
            if self.mode == "age":
                power = power * (len(history) - stamp)
            elif self.mode == "distance":
                distances = torch.stack([(x.float() - v.float()).square().sum(-1) for v in history], -1)
                power = power * distances.gather(-1, stamp)
        return (power*self.down[i]).topk(self.keep, sorted=False).indices

    def forward(self, i, x):
        layer = self.layers[i]
        if self.t in ANCHORS:
            gate, up = layer.fc(x).chunk(2, -1)
            activation = layer.nonlin(gate) * up
            self.cache[i] = (gate, up, activation, torch.zeros_like(activation, dtype=torch.long), [x])
            return layer.proj(activation)
        gate, up, activation, stamp, history = self.cache[i]
        elapsed = len(history) - stamp
        if self.mode != "true_delta":
            ids = self.select(i, x, gate, up, activation, stamp, history)
        new_g, new_u = layer.fc(x).chunk(2, -1)
        fresh = layer.nonlin(new_g) * new_u
        delta2 = (fresh.float() - activation.float()).square()
        if self.mode == "true_delta":
            ids = (delta2 * self.down[i]).topk(self.keep, sorted=False).indices
        en = delta2 * self.down[i]
        selected_age = elapsed.gather(-1, ids)
        self.visits.append(torch.stack((en.gather(-1, ids).sum(), en.sum(),
                                        *((selected_age == a).sum() for a in (1, 2, 3)))))
        gate.scatter_(-1, ids, new_g.gather(-1, ids))
        up.scatter_(-1, ids, new_u.gather(-1, ids))
        activation.scatter_(-1, ids, fresh.gather(-1, ids))
        stamp.scatter_(-1, ids, len(history))
        history.append(x)
        return layer.proj(activation)


def scores(lp, bf, q, labels):
    kl_b = (bf.exp() * (bf - lp)).sum(-1)
    kl_q = (q.exp() * (q - lp)).sum(-1)
    nll = -lp.gather(-1, labels[:, None]).flatten()
    return dict(kl_bf=kl_b.mean().item(), kl_q=kl_q.mean().item(), nll=nll.mean().item(),
                top1_bf=(lp.argmax(-1) == bf.argmax(-1)).float().mean().item(),
                token_kl_bf=kl_b.tolist(), token_kl_q=kl_q.tolist(),
                token_nll=nll.tolist(), chosen=lp.argmax(-1).tolist())


def check():
    # Independent oracle for the timestamp update, including reselected and untouched rows.
    stamp = torch.tensor([[[0, 0, 0, 0], [0, 0, 0, 0]]])
    ids = torch.tensor([[[0], [3]]])
    stamp.scatter_(-1, ids, 1)
    distances = torch.tensor([[[16., 1.], [9., 4.]]])
    if distances.gather(-1, stamp).tolist() != [[[1., 16., 16., 16.], [9., 9., 9., 4.]]]:
        raise ValueError("cross-token or stale-neuron address")
    if (2 - stamp).gather(-1, ids).tolist() != [[[1], [1]]]:
        raise ValueError("incorrect refresh age")


@torch.inference_mode()
def run(args, prepare=None):
    start = perf_counter()
    torch.set_num_threads(8)
    check()
    reference = read(args.previous)
    books = json.loads(args.books.read_text())
    if (reference[0]["revision"] != REV or fingerprint(args.assets / "test.parquet") != reference[0]["wiki_test_sha256"]
            or books["seed"] != 120031 or len(books["books"]) != 8):
        raise ValueError("unexpected model or panel")
    model, tok = load_model(args.assets / "huginn", args.device)
    model.requires_grad_(False)
    quant = FourBit(model)
    layers = [block.mlp for block in model.transformer.core_block]
    with quant.apply():
        moments = [row_moments(layer.fc.weight, 32)[0] for layer in layers]
        down = [layer.proj.weight.float().square().sum(0) for layer in layers]
        if prepare is None:
            modes, metadata = MODES, {}
            def make_runner(mode):
                return Refresh(layers, moments, down, mode)
        else:
            modes, make_runner, metadata = prepare(args, model, tok, layers, moments, down)
    audit = {}
    if getattr(args, "control", None):
        audit = {(r["corpus"], r["i"], r["arm"]):r for r in read(args.control) if r["kind"] == "arm"}
    pos = torch.arange(128, device=args.device)
    freq = model.freqs_cis.index_select(1, pos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", buffering=1) as file:
        def emit(**row):
            file.write(json.dumps(row, allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=reference[0]["wiki_revision"],
             wiki_sha256=reference[0]["wiki_test_sha256"], books_sha256=fingerprint(args.books),
             previous_sha256=fingerprint(args.previous), seeds=[120021, 120031, 120041],
             modes=modes, depths=DEPTHS, anchors=sorted(ANCHORS), fraction=.25,
             torch=str(torch.__version__), device=torch.musa.get_device_name(), bits=4, group=128, **metadata)
        count = 0
        for corpus, i, meta, cpu in documents(args, tok, reference, books):
            ids = cpu.to(args.device)
            if len(cpu) != 129:
                raise ValueError("short evaluation window")
            seed = 120050 + 2*i + int(corpus == "pg19")
            e, _ = model.embed_inputs(ids[None, :-1], position_ids=pos)
            h0 = initial(model, e, seed)
            emit(kind="document", corpus=corpus, i=i, meta=meta, seed=seed,
                 token_sha256=hashlib.sha256(cpu.numpy().astype("<i8").tobytes()).hexdigest(), labels=cpu[1:].tolist())
            def decode(h):
                return readout(model, h, freq)[1].log_softmax(-1)
            h = h0
            for t in range(1,17):
                h = step(model, h, e, freq, t)
            bf = decode(h)
            with quant.apply():
                native = {}
                h = h0
                for t in range(1,17):
                    h = step(model, h, e, freq, t)
                    if t == 2:
                        second = h
                    if t in DEPTHS:
                        native[t] = decode(h)
                def record(name, lp, visits=None, **extra):
                    values = scores(lp, bf, native[16], ids[1:])
                    if (corpus, i, name) in audit:
                        prev = audit[corpus, i, name]
                        if values["chosen"] != prev["chosen"] or any(abs(values[k] - prev[k]) > 1e-5
                                                                   for k in ("kl_bf", "kl_q", "nll")):
                            raise ValueError(f"E120 differs at {corpus} {i} {name}")
                    emit(kind="arm", corpus=corpus, i=i, arm=name, visits=visits, **extra, **values)
                record("bf16_depth16", bf)
                for depth in DEPTHS:
                    record(f"q{depth}", native[depth])
                for mode in modes:
                    runner = make_runner(mode)
                    h = h0
                    with ExitStack() as stack:
                        runner.install(stack)
                        for t in range(1,17):
                            runner.t = t
                            h = step(model, h, e, freq, t)
                            if t == 2 and not torch.equal(h, second):
                                raise ValueError("full anchor differs from native")
                    if len(runner.visits) != 40:
                        raise ValueError("incomplete partial trajectory")
                    extra = {}
                    if getattr(runner, "projection_energy", None):
                        extra["projection_energy"] = torch.stack(runner.projection_energy).sum(0).tolist()
                    record(mode, decode(h), torch.stack(runner.visits).tolist(), **extra)
            count += 1
            if i in (0, 3, 7):
                print(corpus, i, "verified", round(perf_counter()-start,1), flush=True)
        sync(args.device)
        emit(kind="complete", documents=count, seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "texts", "books", "previous", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="musa")
    run(p.parse_args())
