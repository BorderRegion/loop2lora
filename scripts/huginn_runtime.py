"""Small inference routines that call the pinned Huginn implementation."""

import hashlib
from importlib import import_module
import random
import sys

import pyarrow.parquet as pq
import torch
import transformers


def load_model(path, device):
    if device == "musa":
        import torch_musa  # noqa: F401
    path = path.resolve()
    sys.path.insert(0, str(path.parent))
    source = import_module(path.name + ".raven_modeling_minimal")
    model = source.RavenForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
    model.to(device).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model, tokenizer


def article_panel(path, tokenizer, length, count, seed,exclude_titles=()):
    articles = []
    for line in pq.read_table(path, columns=["text"])["text"].to_pylist():
        title = line.strip()
        if title.startswith("= ") and title.endswith(" =") and not title[1:].lstrip().startswith("="):
            articles.append((title, []))
        elif articles:
            articles[-1][1].append(line)
    rng = random.Random(seed)
    rng.shuffle(articles)
    panel = []
    for title, lines in articles:
        if title.strip("= ") in exclude_titles:
            continue
        ids = tokenizer.backend_tokenizer.encode("\n".join(lines), add_special_tokens=False).ids
        if len(ids) <= length:
            continue
        offset = rng.randrange(len(ids) - length)
        values = torch.tensor(ids[offset:offset + length + 1])
        panel.append((dict(article=title.strip("= "), offset=offset,
                           sha256=hashlib.sha256(values.numpy().astype("<i8").tobytes()).hexdigest()), values))
        if len(panel) == count:
            break
    if len(panel) != count:
        raise ValueError(f"only {len(panel)} eligible articles for {count} requested")
    return panel


def initial(model, embeds, seed):
    torch.manual_seed(seed)
    if embeds.device.type == "musa":
        torch.musa.manual_seed(seed)
    return model.initialize_state(embeds)


def step(model, h, embeds, frequencies, depth, cache=None):
    # The released model indexes KV by original unrolled physical layer.
    start = len(model.transformer.prelude) - 1 + (depth - 1) * len(model.transformer.core_block)
    idx = torch.tensor(start, dtype=torch.long)
    return model.core_block_forward(h, embeds, frequencies, None, cache, idx, depth - 1)[0]


def sync(device):
    if device == "musa":
        torch.musa.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
