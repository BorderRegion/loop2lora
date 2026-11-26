"""Drive the native middle FFNs with attention residuals from the current token's first pass."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch

from huginn_runtime import article_panel
from layer_history import REV, WIKI_HASH, digest
from ouro_frontier import load_ouro


PREFIX = 384
COUNT = 64
LAYERS = 24
SEED = 65501
CAUSAL = ("repeat", "mean", "bias", "fitted")


def documents(args, tokenizer):
    if hashlib.sha256(args.wiki.read_bytes()).hexdigest() != WIKI_HASH:
        raise ValueError("different WikiText release")
    excluded = set()
    for path in args.exclude_wiki:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("kind") == "document" and row.get("corpus") in ("wiki", "wiki_test"):
                excluded.add(row["metadata"]["article"])
    wiki = article_panel(args.wiki, tokenizer, PREFIX+COUNT, 4, SEED, exclude_titles=excluded)
    books = json.loads(args.panel.read_text())["books"]
    if len(books) != 4:
        raise ValueError("expected four new books")
    for i, ((wiki_meta, wiki_ids), book) in enumerate(zip(wiki, books, strict=True)):
        yield "wiki", i, wiki_ids, wiki_meta
        raw = (args.texts/Path(book["name"]).name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != book["sha256"]:
            raise ValueError("changed book")
        text = raw.decode()
        start = text.index(" ", len(text)//3 + random.Random(SEED+i).randrange(2048))+1
        ids = tokenizer.backend_tokenizer.encode(text[start:start+20000], add_special_tokens=False).ids
        if len(ids) < PREFIX+COUNT+1:
            raise ValueError("short held-out book")
        yield "pg19", i, torch.tensor(ids[:PREFIX+COUNT+1]), dict(book=book["name"], char_offset=start,
                                                              object_sha256=book["sha256"])


def capture(model, ids):
    observations = [[] for _ in range(LAYERS)]
    settings = {}
    def remember_settings(module, args, kwargs):
        if not settings:
            for key in ("position_ids", "cache_position", "position_embeddings", "attention_mask"):
                settings[key] = kwargs[key]
            if kwargs.get("past_key_value") is not None:
                raise ValueError("nonempty teacher cache")
    def remember(layer):
        def collect(module, args, value):
            observations[layer].append(value.detach()[0])
        return collect
    with ExitStack() as hooks:
        hooks.enter_context(model.model.layers[0].register_forward_pre_hook(remember_settings, with_kwargs=True))
        for i, layer in enumerate(model.model.layers):
            hooks.enter_context(layer.input_layernorm_2.register_forward_hook(remember(i)))
        _, states, _ = model.model(input_ids=ids[None], use_cache=False)
    if len(states) != 4 or any(len(obs) != 4 for obs in observations):
        raise ValueError("missing native residuals")
    observed = torch.stack([torch.stack([o[d] for o in observations]) for d in range(3)])
    return states, observed, settings


def true_pass(model, state, depth, settings):
    for layer in model.model.layers:
        state = layer(state, current_ut=depth, **settings)
    return model.model.norm(state)


def coefficients(gram, cross, ridge):
    gram = gram.double()
    regularizer = gram.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge*regularizer.clamp_min(1e-20))
    return torch.linalg.solve(gram, cross.double()).float()


def estimate(observed):
    """CPU fits. Only the projected and teacher arms receive middle drives from evaluation positions."""
    y = observed[1:].flatten(0, 1)
    def select(tensor, positions):
        return tensor[:,positions].transpose(0,1).cpu().float().contiguous()
    early = slice(64, PREFIX, 2)
    late = slice(PREFIX, PREFIX+COUNT)
    train_x, train_y = select(observed[0], early), select(y, early)
    xm, ym = train_x.mean(0), train_y.mean(0)
    x, y0 = train_x-xm, train_y-ym
    gram = (x @ x.transpose(1,2)).sum(0)
    cross = (x @ y0.transpose(1,2)).sum(0)
    shared = coefficients(gram, cross, 1e-5)
    first, actual = select(observed[0],late), select(y,late)
    xc, yc = first-xm, actual-ym
    gram = xc @ xc.transpose(1,2)
    cross = xc @ yc.transpose(1,2)
    local = coefficients(gram, cross, 1e-7)
    proj = local.transpose(1,2) @ xc
    normal_error = ((cross - gram @ local).norm()/cross.norm().clamp_min(1e-20)).item()
    if normal_error > .001:
        raise ValueError(f"unreliable least-squares projection: {normal_error}")
    predictions = dict(repeat=first.repeat(1,2,1), mean=ym.expand_as(actual),
                       bias=ym+xc.repeat(1,2,1), fitted=ym+shared.T@xc, projected=ym+proj, teacher=actual)
    denom = yc.square().sum(-1)
    site_loss = {arm:(pred-actual).square().sum(-1) for arm,pred in predictions.items()}
    scores = {arm:dict(relative_to_mean=(err.sum()/denom.sum()).item(),
                       layer_relative_to_mean=(err.sum(0)/denom.sum(0).clamp_min(1e-20)).tolist())
              for arm,err in site_loss.items()}
    return predictions, scores, normal_error


def middle_ffns(model, h1, truth, candidate):
    # Matching native sequence shape keeps BF16 GEMM rounding comparable for the exact-replay check.
    middle = truth[1:].flatten(0,1)
    drives = torch.cat((middle[:,:PREFIX], candidate.transpose(0,1).to(middle)), dim=1)
    h = h1
    for depth in range(2):
        for j,layer in enumerate(model.model.layers):
            h = h + drives[depth*LAYERS+j][None]
            f = layer.mlp(layer.post_attention_layernorm(h))
            h = h + layer.post_attention_layernorm_2(f)
        h = model.model.norm(h)
    return h


def log_probs(model, state):
    return model.lm_head(state[0,PREFIX:]).float().log_softmax(-1).cpu()


def compare(pred, teacher, labels):
    kl = (teacher.exp()*(teacher-pred)).sum(-1)
    nll = -pred.gather(-1,labels[:,None]).flatten()
    return dict(kl=kl.tolist(), nll=nll.tolist(), top=pred.argmax(-1).tolist())


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    if json.loads(args.manifest.read_text())["revision"] != REV:
        raise ValueError("unexpected model")
    model, tokenizer, _ = load_ouro(args.ouro, args.device)
    collected = {"wiki":[], "pg19":[]}
    with args.output.open("x", buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r, allow_nan=False)+"\n")
        write(kind="setup", revision=REV, torch=str(torch.__version__), prefix=PREFIX, scored=COUNT,
              wiki_sha256=WIKI_HASH, panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),
              seed=SEED, calibration=list(range(64,PREFIX,2)), roots=["full4","123","134","14"],
              causal=list(CAUSAL), privileged=["projected","teacher"])
        for corpus, i, cpu, metadata in documents(args, tokenizer):
            tick = perf_counter()
            ids = cpu[:-1].to(args.device)
            labels = cpu[PREFIX+1:]
            states, observed, settings = capture(model,ids)
            teacher = log_probs(model,states[3])
            preds, geometry, normal_error = estimate(observed)
            def replace_suffix(prefix_state, suffix_state):
                return torch.cat((prefix_state[:,:PREFIX], suffix_state[:,PREFIX:]),1)
            h3_direct = replace_suffix(states[2],states[0])
            entry_three = replace_suffix(states[1],states[0])
            from_three = true_pass(model,entry_three,2,settings)
            checks = {}
            if not torch.equal(from_three[:,:PREFIX],states[2][:,:PREFIX]):
                raise ValueError("suffix changed past third-pass states")
            roots = {"full4":teacher,"123":log_probs(model,states[2]),
                     "14":log_probs(model,true_pass(model,h3_direct,3,settings)),
                     "134":log_probs(model,true_pass(model,from_three,3,settings))}
            values = {arm:compare(lp,teacher,labels) for arm,lp in roots.items()}
            for arm,drives in preds.items():
                h = middle_ffns(model,states[0],observed,drives)
                if not torch.equal(h[:,:PREFIX],states[2][:,:PREFIX]):
                    raise ValueError(f"changed conditioned prefix in {arm}")
                final = true_pass(model,h,3,settings)
                values[arm] = compare(log_probs(model,final),teacher,labels)
                if arm == "teacher":
                    checks["h3_max_abs"] = (h-states[2]).abs().max().item()
                    checks["max_final_kl"] = max(values[arm]["kl"])
                    if checks["h3_max_abs"] > .005 or checks["max_final_kl"] > .001:
                        raise ValueError(f"exact attention replay failed: {checks}")
            avgs = {a:mean(s["kl"]) for a,s in values.items()}
            collected[corpus].append(avgs)
            write(kind="document", corpus=corpus, i=i, token_sha256=digest(cpu), metadata=metadata,
                  labels=labels.tolist(), scores=values, observation_fit=geometry, projection_normal_error=normal_error,
                  replay=checks, seconds=perf_counter()-tick)
            print(corpus,i,{a:round(v,4) for a,v in avgs.items()},flush=True)
            if corpus == "pg19" and i == 1:
                weak = all(all(mean(r[a] for r in rows) >= 1.2*mean(r["134"] for r in rows)
                               for a in (*CAUSAL,"projected")) for rows in collected.values())
                slow = perf_counter()-start > 75
                write(kind="decision", four_document_quality_stop=weak, resource_stop=slow)
                if weak or slow:
                    break
        write(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","manifest","wiki","texts","panel","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--exclude-wiki",type=Path,nargs="+",required=True)
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
